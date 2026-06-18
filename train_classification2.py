import os
import sys
from pathlib import Path
import argparse
import shutil
import importlib
import logging
import datetime
import numpy as np
import torch
from tqdm import tqdm
from data_utils.LidarDataset2 import LidarDataset2, jitter_online, apply_3d_cutout_online
import provider

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = BASE_DIR
sys.path.append(os.path.join(ROOT_DIR, 'models'))


def parse_args():
    parser = argparse.ArgumentParser('training')
    parser.add_argument('--use_cpu', action='store_true', default=False)
    parser.add_argument('--gpu', type=str, default='0')
    parser.add_argument('--batch_size', type=int, default=24)
    parser.add_argument('--model', default='pointnet_cls')
    parser.add_argument('--num_category', default=40,
                        type=int, choices=[10, 40])
    parser.add_argument('--epoch', default=100, type=int)
    parser.add_argument('--learning_rate', default=0.001, type=float)
    parser.add_argument('--num_point', type=int, default=4096)
    parser.add_argument('--optimizer', type=str, default='Adam')
    parser.add_argument('--log_dir', type=str, default=None)
    parser.add_argument('--decay_rate', type=float, default=1e-4)
    parser.add_argument('--use_normals', action='store_true', default=False)
    return parser.parse_args()


def inplace_relu(m):
    classname = m.__class__.__name__
    if classname.find('ReLU') != -1:
        m.inplace = True


def test(model, loader, num_class=40, use_cpu=False):
    mean_correct = []
    class_acc = np.zeros((num_class, 3))
    classifier = model.eval()
    for j, (points, target) in tqdm(enumerate(loader), total=len(loader)):
        if not use_cpu:
            points, target = points.cuda(), target.cuda()
        points = points.transpose(2, 1)
        pred, _ = classifier(points)
        pred_choice = pred.data.max(1)[1]

        for cat in np.unique(target.cpu()):
            mask = target == cat
            n_cat = mask.sum().item()
            if n_cat > 0:
                classacc = pred_choice[mask].eq(
                    target[mask].long().data).cpu().sum()
                class_acc[cat, 0] += classacc.item() / float(n_cat)
                class_acc[cat, 1] += 1

        correct = pred_choice.eq(target.long().data).cpu().sum()
        batch_size = float(points.size()[0])
        if batch_size > 0:
            mean_correct.append(correct.item() / batch_size)
        else:
            mean_correct.append(0.0)

    class_acc[:, 2] = class_acc[:, 0] / np.maximum(class_acc[:, 1], 1)
    class_acc = np.mean(class_acc[:, 2])
    instance_acc = np.mean(mean_correct)
    return instance_acc, class_acc


def main(args):
    def log_string(s):
        logger.info(s)
        print(s)

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    # ------------------- directorios -------------------
    timestr = str(datetime.datetime.now().strftime('%Y-%m-%d_%H-%M'))
    exp_dir = Path('./log/classification/')
    exp_dir.mkdir(parents=True, exist_ok=True)
    if args.log_dir is None:
        exp_dir = exp_dir.joinpath(timestr)
    else:
        exp_dir = exp_dir.joinpath(args.log_dir)
    exp_dir.mkdir(exist_ok=True)
    checkpoints_dir = exp_dir.joinpath('checkpoints/')
    checkpoints_dir.mkdir(exist_ok=True)
    log_dir = exp_dir.joinpath('logs/')
    log_dir.mkdir(exist_ok=True)

    logger = logging.getLogger("Model")
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler = logging.FileHandler('%s/%s.txt' % (log_dir, args.model))
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    # ------------------- DATA -------------------
    train_path = r"C:\Universidad\TFG\PruebasEnPython\data_npy\clasificacion50_train_raw"
    test_path = r"C:\Universidad\TFG\PruebasEnPython\data_npy\clasificacion50_test"

    augmentations = {
        'cutout': {'func': apply_3d_cutout_online, 'prob': 0.4, 'params': {'cutout_ratio': 0.35}},
        'jitter': {'func': jitter_online, 'prob': 0.5, 'params': {'sigma': 0.003, 'clip': 0.01}},
        'scale_shift': {'func': provider.random_scale_point_cloud, 'prob': 0.7, 'params': {}},
    }

    train_dataset = LidarDataset2(
        npy_dir=train_path, num_points=args.num_point, augmentations=augmentations)
    test_dataset = LidarDataset2(
        npy_dir=test_path, num_points=args.num_point, classes=train_dataset.classes)

    args.num_category = len(train_dataset.classes)
    print("Número de clases:", args.num_category)
    print("Clases:", train_dataset.classes)

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4, drop_last=True)
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)

    # ------------------- MODEL -------------------
    model = importlib.import_module(args.model)
    shutil.copy(f'./models/{args.model}.py', str(exp_dir))
    shutil.copy('models/pointnet2_utils.py', str(exp_dir))
    shutil.copy('./train_classification2.py', str(exp_dir))

    classifier = model.get_model(
        args.num_category, normal_channel=args.use_normals)
    criterion = model.get_loss()
    classifier.apply(inplace_relu)
    if not args.use_cpu:
        classifier = classifier.cuda()
        criterion = criterion.cuda()

    optimizer = torch.optim.Adam(classifier.parameters(), lr=args.learning_rate, betas=(
        0.9, 0.999), eps=1e-08, weight_decay=args.decay_rate)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=20, gamma=0.7)

    start_epoch = 0
    best_instance_acc = 0.0
    best_class_acc = 0.0
    global_step = 0

    # ------------------- TRAINING -------------------
    logger.info('Start training...')
    for epoch in range(start_epoch, args.epoch):
        log_string(f'Epoch {epoch+1}/{args.epoch}')
        classifier.train()
        mean_correct = []

        for batch_id, (points, target) in tqdm(enumerate(train_loader), total=len(train_loader)):
            optimizer.zero_grad()
            points = points.transpose(2, 1)
            if not args.use_cpu:
                points, target = points.cuda(), target.cuda()
            pred, trans_feat = classifier(points)
            loss = criterion(pred, target.long(), trans_feat)
            pred_choice = pred.data.max(1)[1]

            correct = pred_choice.eq(target.long().data).cpu().sum()
            batch_size = float(points.size()[0])
            if batch_size > 0:
                mean_correct.append(correct.item() / batch_size)
            else:
                mean_correct.append(0.0)

            loss.backward()
            optimizer.step()
            global_step += 1

        train_instance_acc = np.mean(mean_correct)
        log_string(f'Train Instance Accuracy: {train_instance_acc:.4f}')

        # ------------------- TEST -------------------
        with torch.no_grad():
            instance_acc, class_acc = test(classifier.eval(
            ), test_loader, num_class=args.num_category, use_cpu=args.use_cpu)

            if instance_acc >= best_instance_acc:
                best_instance_acc = instance_acc
                best_epoch = epoch+1
                # save model
                save_path = checkpoints_dir / 'best_model.pth'
                torch.save({
                    'epoch': best_epoch,
                    'model_state_dict': classifier.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'instance_acc': instance_acc,
                    'class_acc': class_acc
                }, save_path)
                log_string(f'Saved best model at epoch {best_epoch}')

            log_string(
                f'Test Instance Accuracy: {instance_acc:.4f}, Class Accuracy: {class_acc:.4f}')
            log_string(
                f'Best Instance Accuracy: {best_instance_acc:.4f}, Best Class Accuracy: {best_class_acc:.4f}')


if __name__ == "__main__":
    args = parse_args()
    main(args)
