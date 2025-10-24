import os
import cv2
import torch
import utils as vutils
import numpy as np
import pandas as pd
from datasets.samplers import PatientSampler
from models.segwithellip.unetwithellip import UNetWithEllip
from utils import config, utils
from utils.data_utils import get_data
import utils.transforms as T

def get_contours(img):
    """获取连通域
    :param img:输入图片
    :return:最大连通域
    """
    img_bool = img.cpu().numpy()
    img_numpy = img_bool.astype(int)
    img_num = np.array(img_numpy[0,0,:,:]*255,dtype='uint8')
    contours,hierarchy = cv2.findContours(img_num,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    if len(contours)>0:
        contours_0 = contours[0]
    elif len(contours)==0:
        contours_0 = np.array([[[0, 0]],[[0, 1]],[[1, 1]],[[1, 0]]])
    return contours_0


def evaluate(epoch, model, data_loader, image_names, device, threshold, save_detection=None, smooth=1e-10):
    file_2d = os.path.join(save_detection,'dice_2d.csv')
    file_hd = os.path.join(save_detection,'hd.csv')
    torch.set_num_threads(1)
    model.eval()

    dice_2d, dice_3d, hd = {k:[] for k in range(len(threshold))}, {k:[] for k in range(len(threshold))}, {k:[] for k in range(len(threshold))}
    filenames = []
    for images, targets in data_loader:
        images = list(img.to(device) for img in images)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        gt = torch.stack([t["masks"] for t in targets], dim=0)
        id = torch.stack([t["image_id"] for t in targets], dim=0)
        id = id.tolist()[0][0]
        filename = image_names[id]
        filenames.append(filename)
        gt = gt.bool()
        _, outputs = model(images, targets)
        ellipses = torch.stack([t["ellipses"] for t in targets], dim=0)
        ellipse = ellipses[0,0,:]
        
        for out in outputs:
            out_r = torch.round(out)
            vutils.save_image(out_r[:, :, :], os.path.join(vision1, filename), padding=0)

            for n_th,th in enumerate(threshold):
                pred = outputs>th
                intersect = pred&gt
                v_dice_2d = (2*torch.sum(intersect,dim=(1,2,3))+smooth)/(torch.sum(pred,dim=(1,2,3))+torch.sum(gt,dim=(1,2,3))+smooth) 
                dice_2d[n_th].append(v_dice_2d.cpu().numpy())
                cnt_pred = get_contours(pred)
                cnt_gt = get_contours(gt)
                hausdorff_sd = cv2.createHausdorffDistanceExtractor()
                d_pred_gt = hausdorff_sd.computeDistance(cnt_pred,cnt_gt)
                hd[n_th].append(np.array(d_pred_gt))

    dice_2d = [np.hstack(dice_2d[key]) for key in dice_2d.keys()]
    dice_2d = np.vstack(dice_2d).T

    hd = [np.hstack(hd[key]) for key in hd.keys()]
    hd = np.vstack(hd).T
    
    dice_2d = pd.DataFrame(data=dice_2d, index = filenames, columns=threshold)
    hd = pd.DataFrame(data=hd, index = filenames, columns=threshold)

    dice_2d.to_csv(file_2d, mode = 'a', header=True, index=True)
    hd.to_csv(file_hd, mode = 'a', header=True, index=True)


if __name__ == "__main__":
    val_pth = './data/BUSI'
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    args = parser.parse_args()
    utils.init_distributed_mode(args)
    dir_save_root = os.path.join('results','BUSI')
    threshold = [0.001,0.005,0.01]+list(np.arange(0.05,0.9,0.05))
    experiment_name = 'your_experiment_name'
    output_dir = os.path.join(dir_save_root, experiment_name)
    _Configs = config.read_config_file(os.path.join(output_dir, 'config.yaml'))
    assert _Configs['save_params']['experiment_name']==experiment_name, "experiment_name is not right"

    train_params       = _Configs['train_params']
    data_params        = _Configs['data_params']
    net_params         = _Configs['net_params']
    dataset_params     = _Configs['dataset']
    save_params        = _Configs['save_params']
    device = torch.device(_Configs['device'])

    def get_transform():
        transforms = []
        transforms.append(T.ToTensor())
        transforms.append(T.Normalizer(mode=data_params['normalizer_mode']))
        return T.Compose(transforms)

    dataset_test = get_data(root=dataset_params['root_path'],
                                   image_folder=dataset_params['valid_path'][0], 
                                   gt_folder=dataset_params['valid_path'][1], 
                                   transforms=get_transform(),
                                   transform_generator=None, visual_effect_generator=None)
    image_names = dataset_test.image_names

    test_patient_sampler = PatientSampler(dataset_test, dataset_params['grp_regex'], shuffle=False)

    data_loader_test = torch.utils.data.DataLoader(
            dataset_test, batch_size=1,
            collate_fn=utils.collate_fn, pin_memory=True)
    
    net = eval(net_params['model_name'])(net_params['input_dim'], net_params['seg_num_classes'],
                                             net_params['softmax'])

    losses, loss_weights = [], []
    for loss in net_params['losses']:
        losses.append(eval(loss[0])(**loss[1]))
        loss_weights.append(loss[2])
    model = UNetWithEllip(net, losses, loss_weights, softmax=net_params['softmax'])
    model.to(device)

    dice_mean_epoch = []
    dice_std_epoch = []
    hd_mean_epoch = []
    hd_std_epoch = []

    n_epoch = 10
    for epoch in range(n_epoch):
        model_file = 'model_{:02d}'.format(epoch)
        checkpoint = torch.load(os.path.join(output_dir, model_file+'.pth'), map_location='cpu')
        model.load_state_dict(checkpoint['model'], strict=False)
        vision1 = os.path.join(output_dir,'outputs', model_file)
        print('start evaluating {} ...'.format(epoch))
        model.training = False
        evaluate(epoch, model, data_loader_test, image_names=image_names, device=device, threshold=threshold, save_detection=output_dir)
    Dice_epoch = {'mean': dice_mean_epoch,
                    'std': dice_std_epoch}