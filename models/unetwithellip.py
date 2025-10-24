from models.batch_image import BatchImage
from utils.losses import *
from torch.jit.annotations import Tuple, List, Dict, Optional


__all__ = ['UNetWithEllip']

class UNetWithEllip(nn.Module):

    def __init__(self, model, losses, loss_weights, softmax, batch_image=BatchImage,
                size_divisible=32):

        super(UNetWithEllip, self).__init__()
        self.model = model
        nb_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print('##### trainable parameters in model: {}'.format(nb_params))
        self.losses_func = losses
        self.loss_weights = loss_weights
        self.softmax = softmax
        self.batch_image = batch_image(size_divisible)


    def sigmoid_compute_seg_loss(self, seg_preds, targets, image_shape):
        device = seg_preds[0].device
        ytrue = torch.stack([t['masks'] for t in targets],dim=0).long()
        seg_losses = {}
        for nb_level in range(1):
            preds = seg_preds
            stride = image_shape[-1]/preds.shape[-1]
            mask = preds.new_full(preds.shape,0,device=preds.device)
            mask_1 = preds.new_full(preds.shape,0,device=preds.device)
            msk = mask.cpu().numpy()
            ellipse_location = []
            crop_boxes = []
            gt_boxes   = []
            for n_img, target in enumerate(targets):
                boxes = torch.round(target['boxes']/stride).type(torch.int32)
                labels = target['labels']
                ellipses = torch.round(target['ellipses']/stride).type(torch.int32)
                for n in range(len(labels)):
                    box = boxes[n,:]
                    ellipse = ellipses[n,:]
                    c   = labels[n]
                    center_coordinates = (int(ellipse[0].cpu().numpy()),int(ellipse[1].cpu().numpy()))

                    axeslength_1 = (int((ellipse[2]/2+2).cpu().numpy()),int((ellipse[3]/2+2).cpu().numpy())) # 长轴和短轴均扩大
                    axeslength = (int((ellipse[2]/2).cpu().numpy()),int((ellipse[3]/2).cpu().numpy())) 
                    
                    angle = int(ellipse[4].cpu().numpy())
                    msk_0 = msk[n_img,c,:,:]
                    msk_0 = msk_0.astype("uint8")
                    msk_0 = cv2.ellipse(msk_0,center_coordinates,axeslength,angle,0,360,(1,1),-1)
                    msk_1 = cv2.ellipse(msk_0,center_coordinates,axeslength_1,angle,0,360,(1,1),-1)
                    msk_0 = torch.from_numpy(msk_0)
                    msk_1 = torch.from_numpy(msk_1)
                    mask[n_img,c,:,:] = msk_0
                    mask_1[n_img,c,:,:] = msk_1
                    height, width = (box[2]-box[0]+1)/2.0, (box[3]-box[1]+1)/2.0
                    r  = torch.sqrt(height**2+width**2)
                    cx = (box[2]+box[0]+1)//2
                    cy = (box[3]+box[1]+1)//2
                    crop_boxes.append(torch.tensor([n_img, c, cx, cy, r]))
                    gt_boxes.append(torch.tensor([n_img, c, box[0], box[1], box[2], box[3]], dtype=torch.int32, device=device))
                    ellipse_location.append(torch.tensor([n_img, c, ellipse[0],ellipse[1]
                                            ,ellipse[2],ellipse[3],ellipse[4]], dtype=torch.int32, device=device))
            if len(crop_boxes)==0:
                crop_boxes = torch.empty((0,5), device=device)
            else:
                crop_boxes = torch.stack(crop_boxes, dim=0)
            if len(gt_boxes)==0:
                gt_boxes = torch.empty((0,6), device=device)
            else:
                gt_boxes = torch.stack(gt_boxes, dim=0) 

            assert crop_boxes.shape[0]==gt_boxes.shape[0]

            kwargs_opt = {'ypred':preds, 'ytrue':ytrue, 'mask':mask, 'mask_1':mask_1,'ellipse_location':ellipse_location,'gt_boxes':gt_boxes, 'crop_boxes':crop_boxes}
            for loss_func, loss_w in zip(self.losses_func,self.loss_weights):
                loss_keys = loss_func.__call__.__code__.co_varnames
                loss_params = {key:kwargs_opt[key] for key in kwargs_opt.keys() if key in loss_keys}
                loss_v = loss_func(**loss_params)*loss_w

                key_prefix = type(loss_func).__name__+'/'+str(nb_level)+'/'
                loss_v = {key_prefix+str(n):loss_v[n] for n in range(len(loss_v))}
                seg_losses.update(loss_v)
        return seg_losses
    
    def forward(self, images, targets=None):
        # type: (List[Tensor], Optional[List[Dict[str, Tensor]]]) -> Tuple[Dict[str, Tensor], List[Dict[str, Tensor]]]
        """
        Arguments:
            images (list[Tensor]): images to be processed
            targets (list[Dict[Tensor]]): ground-truth boxes present in the image (optional)

        Returns:
            result (list[BoxList] or dict[Tensor]): the output from the model.
                During training, it returns a dict[Tensor] which contains the losses.
                During testing, it returns list[BoxList] contains additional fields
                like `scores`, `labels` and `mask` (for Mask R-CNN models).

        """

        if self.training and targets is None:
            raise ValueError("In training mode, targets should be passed")
        if self.training:
            assert targets is not None
            for target in targets:
                boxes = target["boxes"]
                if isinstance(boxes, torch.Tensor):
                    if len(boxes.shape) != 2 or boxes.shape[-1] != 4:
                        raise ValueError("Expected target boxes to be a tensor"
                                         "of shape [N, 4], got {:}.".format(
                                             boxes.shape))
                else:
                    raise ValueError("Expected target boxes to be of type "
                                     "Tensor, got {:}.".format(type(boxes)))

        original_image_sizes = torch.jit.annotate(List[Tuple[int, int]], [])
        for img in images:
            val = img.shape[-2:]
            assert len(val) == 2
            original_image_sizes.append((val[0], val[1]))

        images, targets = self.batch_image(images, targets)
        if torch.isnan(images.tensors).sum()>0:
            print('image is nan ..............')
        if torch.isinf(images.tensors).sum()>0:
            print('image is inf ..............')   

        if targets is not None:
            for target_idx, target in enumerate(targets):
                boxes = target["boxes"]
                degenerate_boxes = boxes[:, 2:] <= boxes[:, :2]
                if degenerate_boxes.any():
                    # print the first degenerate box
                    bb_idx = torch.where(degenerate_boxes.any(dim=1))[0][0]
                    degen_bb: List[float] = boxes[bb_idx].tolist()
                    raise ValueError("All bounding boxes should have positive height and width."
                                     " Found invalid box {} for target at index {}."
                                     .format(degen_bb, target_idx))

        seg_preds = self.model(images.tensors)

        assert targets is not None
        losses = self.sigmoid_compute_seg_loss(seg_preds, targets, images.tensors.shape)

        return losses, seg_preds

