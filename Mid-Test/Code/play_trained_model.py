# ============================================================
# play_trained_model.py
# Menjalankan hasil training DQN untuk beberapa episode
# dengan watermark di layar simulasi
# ============================================================

from stable_baselines3 import DQN
from rocket_env import SimpleRocketEnv
import time
import pygame  # ← penting untuk menambahkan watermark
import matplotlib.pyplot as plt

if __name__ == "__main__":
    # Ganti nama file model sesuai yang ingin kamu uji
    model_path = "DQN_base_rocket_final.zip"

    # Jumlah episode simulasi
    num_episodes = 10

    # Buat environment dengan tampilan pygame
    env = SimpleRocketEnv(render_mode="human")

    # Muat model yang sudah dilatih
    model = DQN.load(model_path, env=env)

    total_rewards = []

    # ------------------------------------------------------------
    # Jalankan beberapa episode
    # ------------------------------------------------------------
    for episode in range(1, num_episodes + 1):
        obs, _ = env.reset()
        done = False
        truncated = False
        episode_reward = 0
        step = 0

        print(f"\n🚀 Starting Episode {episode}/{num_episodes}")

        # Inisialisasi font untuk watermark
        pygame.font.init()
        font = pygame.font.SysFont("Comis_SansMS", 22, bold=True)
        # 💡 Ganti tulisan ini dengan nama kelompokmu
        watermark_text = "Kelompok 10"

        while not (done or truncated):
            # Prediksi aksi dari model (tanpa eksplorasi)
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = env.step(action)

            # Akumulasi total reward per episode
            episode_reward += reward
            step += 1

            # Render environment (pygame)
            env.render()

            # =====================================================
            # Tambahkan watermark di layar simulasi
            # =====================================================
            if hasattr(env, "screen"):  # pastikan ada layar pygame
                text_surface = font.render(watermark_text, True, (255, 255, 255))
                # posisi teks (pojok kiri bawah)
                env.screen.blit(text_surface, (10, env.screen_h - 30))
                pygame.display.update()

            time.sleep(0.02)  # jeda biar animasi halus

        print(f"🏁 Episode {episode} selesai | Steps: {step} | Total Reward: {episode_reward:.2f}")
        total_rewards.append(episode_reward)

        # jeda sebelum episode berikutnya
        time.sleep(1)

    # ============================================================
#  Tambahkan grafik hasil simulasi (reward per episode)
# ============================================================


    
    



    # ------------------------------------------------------------
    # Rangkuman hasil semua episode
    # ------------------------------------------------------------
    avg_reward = sum(total_rewards) / len(total_rewards)
    print("\n=====================================")
    print(f"🎯 Simulation Finished ({num_episodes} episodes)")
    print(f"📊 Average Total Reward: {avg_reward:.2f}")
    print("=====================================")

    env.close()

    episodes = list(range(1, num_episodes + 1))
    plt.figure(figsize=(8, 5))
    plt.plot(episodes, total_rewards, marker='o', linestyle='-', color='royalblue')
    plt.title(f"Performance of {model_path}")
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("simulation_learning_curve.png", dpi=300)
    plt.show()


