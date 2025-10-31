import cv2
import torch
from torchvision.models.detection import keypointrcnn_resnet50_fpn
from torchvision.transforms import functional as F
import numpy as np
from collections import deque
from heuristics import classify_error, get_error_message

# Configurações de layout
BG_COLOR = (230, 230, 230)  # Cinza suave
VIDEO_BORDER = (50, 50, 50)  # Cor da borda da janela de vídeo
TEXT_COLOR = (30, 30, 30)
FONT = cv2.FONT_HERSHEY_SIMPLEX

# Parâmetros de vídeo
def setup_video_window(frame_width, frame_height):
    # Margens ao redor do vídeo
    top, bottom, left, right = 40, 120, 40, 40
    win_w = left + frame_width + right
    win_h = top + frame_height + bottom
    return win_w, win_h, top, left


def compose_layout(frame, label, message, conf_pct, layout):
    win_w, win_h, top, left = layout
    # Fundo cinza
    bg = np.full((win_h, win_w, 3), BG_COLOR, dtype=np.uint8)
    # Coloca frame com borda
    x0, y0 = left, top
    h, w = frame.shape[:2]
    # Desenha borda
    cv2.rectangle(bg, (x0-2, y0-2), (x0+w+2, y0+h+2), VIDEO_BORDER, 2)
    bg[y0:y0+h, x0:x0+w] = frame
    # Textos fora do vídeo
    line_h = 30
    cv2.putText(bg, f"Execucao: {label.title()}", (left, y0+h+40), FONT, 0.8, TEXT_COLOR, 2)
    cv2.putText(bg, message, (left, y0+h+40+line_h), FONT, 0.6, TEXT_COLOR, 1)
    cv2.putText(bg, f"Confianca: {conf_pct}%", (left, y0+h+40+2*line_h), FONT, 0.6, TEXT_COLOR, 1)
    cv2.putText(bg, "Pressione Q para sair", (left, win_h-40), FONT, 0.5, TEXT_COLOR, 1)
    return bg


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = keypointrcnn_resnet50_fpn(pretrained=True).to(device)
    model.eval()

    cap = cv2.VideoCapture(0)
    ret, sample = cap.read()
    if not ret:
        print("Falha ao acessar a camera.")
        return
    # Prepara layout
    frame_h, frame_w = sample.shape[:2]
    layout = setup_video_window(frame_w, frame_h)

    trunk_buffer = deque(maxlen=15)
    SHOULDER_THRESHOLD = 100

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img_tensor = F.to_tensor(img_rgb).to(device)

        label, message, conf_pct = "--", "Carregando...", 0
        with torch.no_grad():
            outputs = model([img_tensor])

        if outputs[0]['scores'].numel() and outputs[0]['scores'][0] > 0.9:
            kps = outputs[0]['keypoints'][0].cpu().numpy()
            # Índices COCO relevantes
            L_SH, R_SH, L_EL, L_WR, L_HIP = 5, 6, 7, 9, 11
            ls_xy, ls_conf = kps[L_SH][:2], kps[L_SH][2]
            rs_xy = kps[R_SH][:2]
            le_xy, le_conf = kps[L_EL][:2], kps[L_EL][2]
            lw_xy, lw_conf = kps[L_WR][:2], kps[L_WR][2]
            hip_xy, hip_conf = kps[L_HIP][:2], kps[L_HIP][2]

            # Verifica orientação
            if abs(ls_xy[0] - rs_xy[0]) >= SHOULDER_THRESHOLD:
                # Cálculos
                def angle(a, b, c):
                    a, b, c = map(np.asarray, (a, b, c))
                    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a-b, c-b)), np.dot(a-b, c-b)))

                elbow_ang = angle(ls_xy, le_xy, lw_xy)
                shoulder_ang = angle(le_xy, ls_xy, hip_xy)
                wrist_delta = lw_xy[1] - le_xy[1]
                hip_delta = ls_xy[1] - hip_xy[1]

                mid_x = (ls_xy[0] + rs_xy[0]) / 2
                trunk_buffer.append(mid_x)
                trunk_osc = float(np.std(trunk_buffer)) if len(trunk_buffer) > 1 else 0.0

                label = classify_error(elbow_ang, shoulder_ang, wrist_delta, hip_delta, trunk_osc)
                message = get_error_message(label)
                conf_pct = int(min(ls_conf, le_conf, lw_conf, hip_conf) * 100)
            else:
                message = "Fique de frente para a câmera"

        composed = compose_layout(frame, label, message, conf_pct, layout)
        cv2.imshow('Feedback de Postura', composed)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()


