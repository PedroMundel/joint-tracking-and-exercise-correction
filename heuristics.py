# decision_tree_inference.py

def classify_error(elbow_angle: float,
                   shoulder_angle: float,
                   wrist_elbow_delta: float,
                   shoulder_hip_delta: float,
                   trunk_oscillation: float) -> str:
    """
    Classifica o tipo de erro baseado em medidas extraídas dos keypoints.

    Parâmetros
    ----------
    elbow_angle : float
        Ângulo do cotovelo em graus (≈ 0° flexionado, 180° estendido).
    shoulder_angle : float
        Ângulo da linha do braço em relação à linha dos ombros (graus).
        Valores altos indicam braço acima do ombro.
    wrist_elbow_delta : float
        Diferença vertical (em pixels ou unidade normalizada) 
        entre punho e cotovelo: punho_y - cotovelo_y.
        Valores negativos → punho acima do cotovelo.
    shoulder_hip_delta : float
        Diferença vertical entre ombro e quadril. 
        Valores positivos altos indicam ombros elevados.
    trunk_oscillation : float
        Variação (por exemplo, desvio-padrão) no eixo X do tronco 
        ao longo de uma pequena janela temporal.
    """

    # 1) Braços acima do ombro?
    if shoulder_angle > 95:
        return "bracos acima ombro"

    # 2) Cotovelos completamente esticados?
    if elbow_angle > 165 and 15 < shoulder_angle < 60:
        return "cotovelos esticados"
    elif elbow_angle > 180 and shoulder_angle < 15:
        return "cotovelos esticados"
    elif elbow_angle > 180 and shoulder_angle > 60:
        return "cotovelos esticados"

    # 3) Cotovelos muito flexionados?
    if elbow_angle < 130:
        return "flexionando braco"

    # 4) Movimento excessivo do tronco?
    if trunk_oscillation > 19.28:
        return "movimentando tronco"

    # 5) Punho acima do cotovelo?
    if wrist_elbow_delta < -20.30:
        return "punho acima cotovelo"

    # 6) Elevação de ombros?
    if shoulder_hip_delta > 2.05:
        return "subindo ombros"

    # Se nenhum erro for detectado
    return "correto"


# Mensagens associadas a cada label
ERROR_MESSAGES = {
    "bracos acima ombro":
        "A linha do braco passou da linha dos ombros. Mantenha os bracos alinhados com os ombros.",
    "cotovelos esticados":
        "Voce esta mantendo o braco muito rigido (angulo cotovelo ≈ 180°). Relaxe um pouco os cotovelos.",
    "flexionando braco":
        "Você está dobrando demais o cotovelo",
    "movimentando tronco":
        "O tronco esta oscilando para frente e para tras.",
    "punho acima cotovelo":
        "Punho acima do cotovelo. Alinhe punho e cotovelo na mesma altura.",
    "subindo ombros":
        "Você está elevando os ombros usando trapezio. Relaxe os ombros e use apenas o braço.",
    "correto":
        "Postura correta."
}


def get_error_message(label: str) -> str:
    """Retorna a mensagem associada à label de erro."""
    return ERROR_MESSAGES.get(label, "")
