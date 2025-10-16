# ============================================================
# train_dqn_rocket.py
# Versi final — training penuh sampai selesai
# ============================================================

from rocket_env import SimpleRocketEnv
from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.env_util import make_vec_env

# ------------------------------------------------------------
# 1. Fungsi pembuat environment
# ------------------------------------------------------------
def make_env():
    env = SimpleRocketEnv(render_mode=None)
    env = Monitor(env)
    return env

# Gunakan 1 environment vectorized
env = make_vec_env(make_env, n_envs=1)

# ------------------------------------------------------------
# 2. Hyperparameter umum
# ------------------------------------------------------------
hyperparams = dict(
    learning_rate=1e-4,
    buffer_size=100000,
    learning_starts=1000,
    batch_size=64,
    tau=1.0,
    gamma=0.99,
    train_freq=4,
    target_update_interval=1000,
    exploration_fraction=0.1,
    exploration_final_eps=0.05,
    verbose=1,
)

# ------------------------------------------------------------
# 3. Fungsi training satu varian
# ------------------------------------------------------------
def train_variant(model_name, total_steps=50_000):
    print(f"\n=== Training {model_name} ===")

    # Gunakan arsitektur dueling (SB3 sudah aktif secara default)
    if "Dueling" in model_name:
        policy_kwargs = dict(net_arch=[256, 256])
        print("Using Dueling DQN architecture (default in SB3).")
    else:
        policy_kwargs = dict(net_arch=[128, 128])

    model = DQN(
        "MlpPolicy",
        env,
        policy_kwargs=policy_kwargs,
        tensorboard_log=f"./tb_logs/{model_name}/",
        **hyperparams,
    )

    model.learn(total_timesteps=total_steps)
    model.save(f"{model_name}_rocket_final")

    mean_reward, std_reward = evaluate_policy(model, make_env(), n_eval_episodes=5)
    print(f"{model_name} → Mean reward: {mean_reward:.2f} ± {std_reward:.2f}")
    return model


# ------------------------------------------------------------
# 4. Training fleksibel (bisa pilih model mana saja)
# ------------------------------------------------------------

# Tentukan model apa yang mau kamu latih:
# Kamu bisa ubah ini jadi ["DQN_base", "DoubleDQN", "DuelingDQN"]
# atau cuma ["DuelingDQN"] kalau ingin satu model saja.
models_to_train = ["DuelingDQN_rocket_final"]

# Dictionary untuk menyimpan hasil model yang sudah dilatih
trained_models = {}

# Loop untuk training tiap model
for name in models_to_train:
    trained_models[name] = train_variant(name, total_steps=50_000)

# ------------------------------------------------------------
# 5. Evaluasi akhir (otomatis untuk semua model di atas)
# ------------------------------------------------------------
for name, model in trained_models.items():
    print(f"\nEvaluating {name} ...")
    mean, std = evaluate_policy(model, make_env(), n_eval_episodes=10, render=False)
    print(f"{name}: Mean Reward = {mean:.2f} ± {std:.2f}")

print("\n✅ Training selesai! Model akhir disimpan di direktori ini.")

