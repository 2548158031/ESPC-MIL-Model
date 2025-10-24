import torch
from utils.losses_func import box_location_loss, elliptical_shape_loss
from utils.losses_func import *
from torch import nn

# ypred: predicted network output
# ytrue: true segmentation mask
# mask:  mask with bounding box region equal to 1
# gt_boxes: bounding boxes of objects 

class CrossEntropyLoss():
    def __init__(self, mode='all', epsilon=1e-6):
        self.mode = mode
        self.epsilon = epsilon

    def __call__(self, ypred, ytrue):
        ypred = torch.clamp(ypred, self.epsilon, 1-self.epsilon)
        loss_pos = -ytrue*torch.log(ypred)
        loss_neg  = -(1-ytrue)*torch.log(1-ypred)

        loss_pos = torch.sum(loss_pos,dim=(0,2,3))
        loss_neg = torch.sum(loss_neg, dim=(0,2,3))
        nb_pos = torch.sum(ytrue,dim=(0,2,3))
        nb_neg = torch.sum(1-ytrue,dim=(0,2,3))

        if self.mode=='all':
            loss  = (loss_pos+loss_neg)/(nb_pos+nb_neg)
        elif self.mode=='balance':
            loss  = (loss_pos/nb_pos+loss_neg/nb_neg)/2
        return loss

# Focal loss
class FocalLoss():
    def __init__(self, mode='all', alpha = 0.25, gamma = 2, epsilon=1e-6):
        self.mode = mode
        self.alpha = alpha        
        self.gamma = gamma
        self.epsilon = epsilon

    def __call__(self, ypred, mask_1):
        ypred = torch.clamp(ypred, self.epsilon, 1-self.epsilon)
        device = ypred.device
        num_classes = ypred.shape[1]
        losses    = torch.zeros((num_classes,), dtype=ypred.dtype, device=device)
        New_pred = ypred.new_full(ypred.shape,0,device=ypred.device)
        for n_img in range(ypred.size()[0]):
            for n in range(ypred.size()[1]):
                Ypred = ypred[n_img,n,:,:]
                Ypred_round = torch.round(Ypred)
                Ypred_round = Ypred_round.cpu().detach().numpy()
                Ypred_round = Ypred_round.astype("uint8")
                ypred_ellipse = cnt2elliptical(Ypred_round)
                Ellip = New_pred[n_img,n,:,:].cpu().detach().numpy()
                center_coordinates = (int(ypred_ellipse[0]),int(ypred_ellipse[1]))
                axeslength = (int((ypred_ellipse[2]/2)),int((ypred_ellipse[3]/2)))
                angle = int(ypred_ellipse[4])
                Ellip = Ellip.astype("uint8")
                Ellip = cv2.ellipse(Ellip,center_coordinates,axeslength,angle,0,360,(1,1),-1)
                Ellip = torch.from_numpy(Ellip)
                Ellip_cuda = Ellip.cuda()
                Y_pred = ypred[n_img,n,:,:]
                new_p = Y_pred * Ellip_cuda
                New_pred[n_img,n,:,:] = new_p

        loss_pos = -mask_1*torch.log(New_pred) * (1-New_pred)**self.gamma * self.alpha
        loss_neg  = -(1-mask_1)*torch.log(1-ypred) * ypred**self.gamma * (1-self.alpha)

        loss_pos = torch.sum(loss_pos,dim=(0,2,3))
        loss_neg = torch.sum(loss_neg, dim=(0,2,3))
        nb_pos = torch.sum(mask_1,dim=(0,2,3))
        nb_neg = torch.sum(1-mask_1,dim=(0,2,3))

        if self.mode=='all':
            losses[0]  = (loss_pos+loss_neg)/(nb_pos+nb_neg)
        elif self.mode=='balance':
            losses[0]  = (loss_pos/nb_pos+loss_neg/nb_neg)/2

        
        return losses


class MILUnarySigmoidLoss():
    def __init__(self, mode='all', focal_params={'alpha':0.25, 'gamma':2.0, 'sampling_prob':1.0}, epsilon=1e-6):
        super(MILUnarySigmoidLoss, self).__init__()
        self.mode = mode
        self.focal_params = focal_params
        self.epsilon = epsilon
        
    def __call__(self, ypred, mask, gt_boxes):
        loss = mil_unary_sigmoid_loss(ypred, mask, gt_boxes, mode=self.mode,
                                      focal_params=self.focal_params, epsilon=self.epsilon)
        return loss


class MILUnaryApproxSigmoidLoss():
    def __init__(self, mode='all', method='gm', gpower=4, 
                 focal_params={'alpha':0.25, 'gamma':2.0, 'sampling_prob':1.0}, epsilon=1e-6):
        super(MILUnaryApproxSigmoidLoss, self).__init__()
        self.mode = mode
        self.method = method
        self.gpower = gpower
        self.focal_params = focal_params
        self.epsilon = epsilon 
        
    def __call__(self, ypred, mask, gt_boxes):
        loss = mil_unary_approx_sigmoid_loss(ypred, mask, gt_boxes, mode=self.mode,
                                             method=self.method, gpower=self.gpower, 
                                             focal_params=self.focal_params, epsilon=self.epsilon)
        return loss


class MILUnaryParallelSigmoidLoss():
    def __init__(self, mode='all', angle_params=(-45,46,5), 
                       focal_params={'alpha':0.25, 'gamma':2.0, 'sampling_prob':1.0}, 
                       obj_size=0, epsilon=1e-6):
        super(MILUnaryParallelSigmoidLoss, self).__init__()
        self.mode           = mode
        self.angle_params   = angle_params
        self.focal_params   = focal_params
        self.obj_size       = obj_size
        self.epsilon        = epsilon
        
    def __call__(self, ypred, mask, crop_boxes):
        loss = mil_parallel_unary_sigmoid_loss(ypred, mask, crop_boxes, angle_params=self.angle_params,
                                               mode=self.mode, focal_params=self.focal_params, 
                                               obj_size=self.obj_size, epsilon=self.epsilon)
        return loss


class MILUnaryParallelApproxSigmoidLoss():
    def __init__(self, mode='all', angle_params=(-45,46,5), method='gm', gpower=4, 
                 focal_params={'alpha':0.25, 'gamma':2.0, 'sampling_prob':1.0}, 
                 obj_size=0, epsilon=1e-6):
        super(MILUnaryParallelApproxSigmoidLoss, self).__init__()
        self.mode           = mode
        self.angle_params   = angle_params
        self.method         = method
        self.gpower         = gpower
        self.focal_params   = focal_params
        self.obj_size       = obj_size
        self.epsilon        = epsilon
        
    def __call__(self, ypred, mask, crop_boxes,ellipse_location):
        loss = mil_parallel_approx_sigmoid_loss(ypred, mask, crop_boxes, ellipse_location, angle_params=self.angle_params,
                                               mode=self.mode, focal_params=self.focal_params, 
                                               obj_size=self.obj_size, epsilon=self.epsilon)
        return loss


class MILPairwiseLoss():
    def __init__(self, softmax=True, exp_coef=-1):
        super(MILPairwiseLoss, self).__init__()
        self.softmax = softmax
        self.exp_coef = exp_coef
        
    def __call__(self, ypred, mask):
        loss = mil_pairwise_loss(ypred, mask, softmax=self.softmax, exp_coef=self.exp_coef)
        return loss
