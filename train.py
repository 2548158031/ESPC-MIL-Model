import datetime
import os
import time
import numpy as np
import pandas as pd
import matplotlib.pylab as plt
import argparse
from datasets.transform import random_transform_generator
from datasets.image import random_visual_effect_generator
from datasets.samplers import PatientSampler
from models.segwithellip.unetwithellip import UNetWithEllip
from utils.early_stop import EarlyStopping
from utils import config, utils
from utils.data_utils import get_data
from utils.engine import train_one_epoch, validate_loss
import utils.transforms as T
from Configs._C_BUSI import _Config

parser = argparse.ArgumentParser(description=__doc__)
args = parser.parse_args()
utils.init_distributed_mode(args)
assert _Config['save_params']['experiment_name'] is not None, "experiment_name has to be set"

train_params       = _Config['train_params']
data_params        = _Config['data_params']
net_params         = _Config['net_params']
net_params_1       = _Config['net_params']
dataset_params     = _Config['dataset']
save_params        = _Config['save_params']
data_visual_aug    = data_params['data_visual_aug']
data_transform_aug = data_params['data_transform_aug']


output_dir = os.path.join(save_params['dir_save'],save_params['experiment_name'])
os.makedirs(output_dir, exist_ok=True)
if not train_params['test_only']:
    config.save_config_file(os.path.join(output_dir,'config.yaml'), _C)
    print("saving files to {:s}".format(output_dir))
device = torch.device(_Config['device'])

def get_transform():
    transforms = []
    transforms.append(T.ToTensor())
    transforms.append(T.Normalizer(mode=data_params['normalizer_mode']))
    return T.Compose(transforms)

if data_transform_aug['aug']:
    transform_generator = random_transform_generator(
        min_rotation=data_transform_aug['min_rotation'],
        max_rotation=data_transform_aug['max_rotation'],
        min_translation=data_transform_aug['min_translation'],
        max_translation=data_transform_aug['max_translation'],
        min_shear=data_transform_aug['min_shear'],
        max_shear=data_transform_aug['max_shear'],
        min_scaling=data_transform_aug['min_scaling'],
        max_scaling=data_transform_aug['max_scaling'],
        flip_x_chance=data_transform_aug['flip_x_chance'],
        flip_y_chance=data_transform_aug['flip_y_chance'],
        )
else:
    transform_generator = None
if data_visual_aug['aug']:
    visual_effect_generator = random_visual_effect_generator(
        contrast_range=data_visual_aug['contrast_range'],
        brightness_range=data_visual_aug['brightness_range'],
        hue_range=data_visual_aug['hue_range'],
        saturation_range=data_visual_aug['saturation_range']
        )
else:
    visual_effect_generator = None
print('---data augmentation---')
print('transform: ',transform_generator)
print('visual: ',visual_effect_generator)

print("Loading data")
dataset = get_data(root=dataset_params['root_path'],
                           image_folder=dataset_params['train_path'][0],
                           gt_folder=dataset_params['train_path'][1],
                           transforms=get_transform(),
                           transform_generator=transform_generator,
                           visual_effect_generator=visual_effect_generator)
dataset_test = get_data(root=dataset_params['root_path'],
                           image_folder=dataset_params['valid_path'][0],
                           gt_folder=dataset_params['valid_path'][1],
                           transforms=get_transform(),
                           transform_generator=None, visual_effect_generator=None)

train_sampler = torch.utils.data.RandomSampler(dataset)
train_batch_sampler = torch.utils.data.BatchSampler(
        train_sampler, train_params['batch_size'], drop_last=True)
test_patient_sampler = PatientSampler(dataset_test, dataset_params['grp_regex'], shuffle=False)

data_loader = torch.utils.data.DataLoader(
    dataset, batch_sampler=train_batch_sampler, num_workers=data_params['workers'],
    collate_fn=utils.collate_fn, pin_memory=True)

data_loader_test = torch.utils.data.DataLoader(
    dataset_test, batch_size=1,
    batch_sampler=test_patient_sampler, num_workers=data_params['workers'],
    collate_fn=utils.collate_fn, pin_memory=True)

net = eval(net_params['model_name'])(net_params['input_dim'], net_params['seg_num_classes'],
                                     net_params['softmax'])

losses, loss_weights = [], []
for loss in net_params['losses']:
    losses.append(eval(loss[0])(**loss[1]))
    loss_weights.append(loss[2])
model = UNetWithEllip(net, losses, loss_weights, softmax=net_params['softmax'])
model.to(device)

losses_1, loss_weights_1 = [], []
for loss in net_params['losses_1']:
    losses_1.append(eval(loss[0])(**loss[1]))
    loss_weights_1.append(loss[2])
model_1 = UNetWithEllip(net, losses_1, loss_weights_1, softmax=net_params['softmax'])
model_1.to(device)

params = [p for p in model.parameters() if p.requires_grad]
if train_params['optimizer']=='SGD':
    optimizer = torch.optim.SGD(params, lr=train_params['lr'],
                                momentum=train_params['momentum'], weight_decay=train_params['weight_decay'])
elif train_params['optimizer']=='Adam':
    optimizer = torch.optim.Adam(params, lr=train_params['lr'], betas=train_params['betas'])

lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min',
                                                          factor=train_params['factor'],
                                                          patience=train_params['patience'])
early_stop = EarlyStopping(patience=2*train_params['patience'])

if train_params['resume']:
    print('resuming model {}'.format(train_params['resume']))
    checkpoint = torch.load(os.path.join(output_dir, train_params['resume']), map_location='cpu')
    optimizer.load_state_dict(checkpoint['optimizer'])
    lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])
    train_params['start_epoch'] = checkpoint['epoch'] + 1

torch.autograd.set_detect_anomaly(True)
model.training = True
model_1.training = True
if train_params['test_only']:
    val_metric_logger = validate_loss(model, data_loader_test, device)
else:
    print("Start training")
    start_time = time.time()
    summary = {'epoch':[]}
    for epoch in range(train_params['start_epoch'], train_params['epochs']):
        if args.distributed:
            train_sampler.set_epoch(epoch)
        metric_logger = train_one_epoch(model, optimizer, data_loader, device, epoch,
                        train_params['clipnorm'], train_params['print_freq'])
        if output_dir:
            utils.save_on_master({
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'lr_scheduler': lr_scheduler.state_dict(),
                'args': args,
                'epoch': epoch},
                os.path.join(output_dir, 'model_{:02d}.pth'.format(epoch)))
        val_metric_logger = validate_loss(model, data_loader_test, device)
        summary['epoch'].append(epoch)
        for name, meter in metric_logger.meters.items():
            if name=='lr':
                v = meter.global_avg
            else:
                v = float(np.around(meter.global_avg,4))
            if epoch==0:
                summary[name] = [v]
            else:
                summary[name].append(v)
        for name, meter in val_metric_logger.meters.items():
            v = float(np.around(meter.global_avg,4))
            if epoch==0:
                summary[name] = [v]
            else:
                summary[name].append(v)
        summary_save = pd.DataFrame(summary)
        summary_save.to_csv(os.path.join(output_dir,'summary.csv'), index=False)

        val_loss = val_metric_logger.meters['val_loss'].global_avg
        lr_scheduler.step(val_loss)

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str))

