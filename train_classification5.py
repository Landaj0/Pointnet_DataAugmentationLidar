from tqdm import tqdm
from pathlib import Path
import argparse
import shutil
import importlib
import logging
import datetime
import numpy as np
import torch
from torch.utils.data import WeightedRandomSampler  # Añadido el import
import sys
import os
from data_utils.LidarDataset4 import LidarDataset4

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = BASE_DIR
sys.path.append(os.path.join(ROOT_DIR, 'models'))


def parse_args():
    parser = argparse.ArgumentParser('training')
    parser.add_argument('--use_cpu', action='store_true',
                        default=False, help='use cpu mode')
    parser.add_argument('--gpu', type=str, default='0',
                        help='specify gpu device')
    parser.add_argument('--batch_size', type=int, default=20,
                        help='batch size in training')
    parser.add_argument('--model', default='pointnet_cls',
                        help='model name [default: pointnet_cls]')
    parser.add_argument('--epoch', default=500, type=int,
                        help='number of epoch in training')
    parser.add_argument('--learning_rate', default=0.001,
                        type=float, help='learning rate in training')
    parser.add_argument('--num_point', type=int,
                        default=2048, help='Point Number')
    parser.add_argument('--optimizer', type=str,
                        default='Adam', help='optimizer for training')
    parser.add_argument('--log_dir', type=str,
                        default=None, help='experiment root')
    parser.add_argument('--decay_rate', type=float,
                        default=1e-4, help='decay rate')
    parser.add_argument('--use_normals', action='store_true',
                        default=False, help='use normals')
    return parser.parse_args()


def inplace_relu(m):
    classname = m.__class__.__name__
    if classname.find('ReLU') != -1:
        m.inplace = True


def log_string(str_msg, logger):
    logger.info(str_msg)
    print(str_msg)


# --- FUNCIÓN TEST MODIFICADA PARA GUARDAR ERRORES ---
def test(model, loader, class_names=None, num_class=40, use_cpu=False):
    mean_correct = []
    class_acc_stats = np.zeros((num_class, 2))
    classifier = model.eval()

    errores = []

    for j, batch_data in tqdm(enumerate(loader), total=len(loader)):
        # Soporte para Datasets que devuelven el nombre del archivo
        if len(batch_data) == 3:
            points, target, filenames = batch_data
        else:
            points, target = batch_data
            filenames = ["Archivo_Desconocido"] * len(target)

        if not use_cpu:
            points, target = points.cuda(), target.cuda()

        points = points.transpose(2, 1)
        pred, _ = classifier(points)
        pred_choice = pred.data.max(1)[1]

        for i, (t, p) in enumerate(zip(target.cpu().numpy(), pred_choice.cpu().numpy())):
            if t == p:
                class_acc_stats[t, 0] += 1
            else:
                nombre_clase_real = class_names[t] if class_names else str(t)
                nombre_clase_pred = class_names[p] if class_names else str(p)
                errores.append({
                    'archivo': filenames[i] if isinstance(filenames[i], str) else str(filenames[i]),
                    'real': nombre_clase_real,
                    'prediccion': nombre_clase_pred
                })

            class_acc_stats[t, 1] += 1

        correct = pred_choice.eq(target.long().data).cpu().sum()
        mean_correct.append(correct.item() / float(points.size()[0]))

    class_accuracies = []
    for i in range(num_class):
        if class_acc_stats[i, 1] > 0:
            class_accuracies.append(
                class_acc_stats[i, 0] / class_acc_stats[i, 1])

    instance_acc = np.mean(mean_correct)
    mean_class_acc = np.mean(class_accuracies) if class_accuracies else 0
    return instance_acc, mean_class_acc, errores


def main(args):
    '''HYPER PARAMETER'''
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    '''CREATE DIR'''
    timestr = str(datetime.datetime.now().strftime('%Y-%m-%d_%H-%M'))
    exp_dir = Path('./log/classification/')
    if args.log_dir is None:
        exp_dir = exp_dir.joinpath(timestr)
    else:
        exp_dir = exp_dir.joinpath(args.log_dir)
    exp_dir.mkdir(parents=True, exist_ok=True)

    checkpoints_dir = exp_dir.joinpath('checkpoints/')
    checkpoints_dir.mkdir(exist_ok=True)
    log_path = exp_dir.joinpath('logs/')
    log_path.mkdir(exist_ok=True)

    '''LOG'''
    logger = logging.getLogger("Model")
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler = logging.FileHandler('%s/%s.txt' % (log_path, args.model))
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    log_string('PARAMETER ...', logger)
    log_string(str(args), logger)

    '''DATA LOADING'''
    # RECUERDA: Apunta a tu dataset original/crudo, no al upsampled manual
    train_path = r"C:\Universidad\TFG\PruebasEnPython\data_npy\Dataset_Con_Clases_Minoritarias_Upsampled_Train"
    test_path = r"C:\Universidad\TFG\PruebasEnPython\data_npy\Dataset_Con_Clases_Minoritarias_Test"

    # Volvemos a un augmentation estándar y moderado para todo
    train_aug_probs = {
        'jitter': 0.3,
        'upsample': 0.0,
        'scale': 0.3,
        'cutout': 0.3
    }

    train_dataset = LidarDataset4(
        npy_dir=train_path,
        num_points=args.num_point,
        aug_probs=train_aug_probs,
        adaptive_augmentation=False  # Desactivamos el augmentation adaptativo por ahora
    )

    test_dataset = LidarDataset4(
        npy_dir=test_path, num_points=args.num_point, classes=train_dataset.classes)

    # === LÓGICA DEL SAMPLER CORREGIDA PARA LIDARDATASET4 ===
    log_string("Calculando pesos para el WeightedRandomSampler...", logger)

    # 1. Convertimos class_weights en un DICCIONARIO para poder buscar por texto
    class_weights = {}
    for cls_name in train_dataset.classes:
        count = train_dataset.class_counts.get(cls_name, 0)
        # Inversamente proporcional a la cantidad de archivos
        weight = 1.0 / count if count > 0 else 0.0
        class_weights[cls_name] = weight

    # 2. Asignamos el peso buscando el STRING del label directamente en el diccionario
    sample_weights = [class_weights[label] for label in train_dataset.labels]
    sample_weights = torch.DoubleTensor(sample_weights)

    # 3. Creamos el Sampler
    sampler = WeightedRandomSampler(
        weights=sample_weights, num_samples=len(sample_weights), replacement=True)
    # =====================================================

    # Logs de resumen
    log_string("\n" + "="*30, logger)
    log_string(f"RESUMEN DEL DATASET", logger)
    log_string("="*30, logger)
    log_string(f"Total Clases: {len(train_dataset.classes)}", logger)
    log_string(f"Distribución de Archivos (Train):", logger)
    for cls_name, count in train_dataset.class_counts.items():
        log_string(f"  - {cls_name}: {count} archivos", logger)
        log_string("-" * 30, logger)
        log_string("Augmentation (Aplicado por el Sampler):", logger)
    for aug, prob in train_aug_probs.items():
        log_string(f"  - {aug}: {prob*100}%", logger)
        log_string("="*30 + "\n", logger)

    # DataLoader ACTUALIZADO: usamos 'sampler' (lo que obliga a quitar shuffle=True) y num_workers=4
    trainDataLoader = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size, sampler=sampler, num_workers=4, drop_last=True)
    testDataLoader = torch.utils.data.DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4, drop_last=True)

    '''MODEL LOADING'''
    num_class = len(train_dataset.classes)
    model_lib = importlib.import_module(args.model)
    classifier = model_lib.get_model(
        num_class, normal_channel=args.use_normals)
    criterion = model_lib.get_loss()
    classifier.apply(inplace_relu)

    if not args.use_cpu:
        classifier = classifier.cuda()
        criterion = criterion.cuda()

    optimizer = torch.optim.Adam(classifier.parameters(
    ), lr=args.learning_rate, weight_decay=args.decay_rate)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=20, gamma=0.7)

    best_instance_acc = 0.0
    best_class_acc = 0.0

    # --- AÑADIDO: Diccionario inverso para traducir el ID de clase a Nombre real ---
    idx_to_class = {v: k for k, v in train_dataset.class2id.items()}

    log_string('Start training...', logger)
    for epoch in range(args.epoch):
        log_string('Epoch %d/%d:' % (epoch + 1, args.epoch), logger)
        mean_correct = []
        classifier.train()

        for batch_id, batch_data in tqdm(enumerate(trainDataLoader, 0), total=len(trainDataLoader)):
            # Soporte por si LidarDataset4 devuelve el nombre del archivo
            if len(batch_data) == 3:
                points, target, _ = batch_data
            else:
                points, target = batch_data

            if not args.use_cpu:
                points, target = points.cuda(), target.cuda()
            optimizer.zero_grad()
            points = points.transpose(2, 1)
            pred, trans_feat = classifier(points)
            loss = criterion(pred, target.long(), trans_feat)
            loss.backward()
            optimizer.step()
            pred_choice = pred.data.max(1)[1]
            correct = pred_choice.eq(target.long().data).cpu().sum()
            mean_correct.append(correct.item() / float(points.size()[0]))

        scheduler.step()
        train_acc = np.mean(mean_correct)
        log_string('Train Instance Accuracy: %f' % train_acc, logger)

        with torch.no_grad():
            # --- AÑADIDO: Pasamos class_names a test() y recibimos errores ---
            instance_acc, class_acc, errores = test(
                classifier.eval(), testDataLoader, class_names=idx_to_class, num_class=num_class, use_cpu=args.use_cpu)

            log_string('Test Instance Accuracy: %f, Class Accuracy: %f' %
                       (instance_acc, class_acc), logger)

            if (instance_acc >= best_instance_acc):
                best_instance_acc = instance_acc
                savepath = str(checkpoints_dir) + '/best_model.pth'
                log_string('Saving at %s' % savepath, logger)
                state = {
                    'epoch': epoch + 1,
                    'instance_acc': instance_acc,
                    'class_acc': class_acc,
                    'model_state_dict': classifier.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                }
                torch.save(state, savepath)

                # --- AÑADIDO: Guardar el reporte de fallos en el .txt ---
                fallos_path = exp_dir.joinpath('errores_mejor_modelo.txt')
                with open(fallos_path, 'w', encoding='utf-8') as f:
                    f.write(
                        f"--- FALLOS DEL MEJOR MODELO (Epoch {epoch+1}) ---\n")
                    f.write(
                        f"Instance Accuracy: {instance_acc:.4f} | Class Accuracy: {class_acc:.4f}\n")
                    f.write("-" * 50 + "\n")
                    for err in errores:
                        f.write(f"Archivo: {err['archivo']} \n")
                        f.write(f"  -> Realidad: {err['real']} \n")
                        f.write(f"  -> Predijo : {err['prediccion']} \n")
                        f.write("-" * 30 + "\n")

            if (class_acc >= best_class_acc):
                best_class_acc = class_acc

            log_string('Best Instance Accuracy: %f, Best Class Accuracy: %f' % (
                best_instance_acc, best_class_acc), logger)


if __name__ == '__main__':
    args = parse_args()
    main(args)
