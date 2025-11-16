import matplotlib.pyplot as plt

def plot_cosine_log(sd_module, save_path="cosine_similarity.png"):
    plt.plot(sd_module.cosine_log["F1"], label="F1")
    plt.plot(sd_module.cosine_log["F2"], label="F2")
    plt.plot(sd_module.cosine_log["F3"], label="F3")

    plt.xlabel("iteration")
    plt.ylabel("cosine similarity")
    plt.legend()
    plt.title("Teacher-Student Cosine Similarity")

    # 이미지 저장
    plt.savefig(save_path, dpi=300, bbox_inches="tight")

    # 메모리 초기화 (여러 번 그릴 때 필요)
    plt.close()