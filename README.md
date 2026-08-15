# Cloud Fraud Detection Platform on AWS

Nền tảng phát hiện gian lận thẻ tín dụng chạy trên hạ tầng cloud **tự dựng bằng Terraform**: VPC riêng, Bastion, máy tính toán CPU (và tùy chọn GPU), Load Balancer, rồi huấn luyện **LightGBM** trên dữ liệu giao dịch thật.

Repo này không phải bài nộp lớp. Đây là dự án cá nhân về **infrastructure as code** — cách thiết kế mạng an toàn, bung máy bằng một lệnh, và chứng minh workload ML chạy được trên đó.

---

## Bài toán

Gian lận thẻ tín dụng là bài toán **lệch lớp cực mạnh**. Trong bộ [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) có **284.807** giao dịch, nhưng chỉ **492** giao dịch gian lận (~0.17%).

Nếu chỉ nhìn Accuracy, một mô hình “luôn đoán bình thường” đã đúng ~99.8% — và hoàn toàn vô dụng. Nền tảng này cố ý đánh giá bằng **AUC-ROC, Precision, Recall, F1**, đo luôn **thời gian train** và **tốc độ inference**, để hạ tầng không chỉ “chạy được” mà còn **đo được**.

Luồng mặc định dùng CPU (`t3.medium`) + LightGBM: rẻ, không cần quota GPU, không cần token Hugging Face. Khi cần, cùng một bộ Terraform có thể lật sang node GPU + vLLM để phục vụ LLM.

---

## Kiến trúc

Internet không được SSH thẳng vào máy train. Mọi thứ nằm trong VPC `10.0.0.0/16`. Bastion đứng ở public subnet; compute node nằm private subnet, ra internet qua NAT Gateway (cài package, tải dataset), nhận traffic ứng dụng từ ALB.

```mermaid
flowchart TB
  User["Bạn / máy local"]
  IGW["Internet Gateway"]
  ALB["Application Load Balancer :80"]
  Bastion["Bastion Host<br/>t3.micro · public subnet"]
  NAT["NAT Gateway"]
  Compute["Compute Node · private subnet<br/>CPU: t3.medium + LightGBM<br/>tuỳ chọn GPU: g4dn.xlarge + vLLM"]

  subgraph VPC["VPC 10.0.0.0/16 · 2 AZ"]
    subgraph Public["Public subnets"]
      Bastion
      ALB
      NAT
    end
    subgraph Private["Private subnets"]
      Compute
    end
  end

  User -->|"SSH :22"| IGW --> Bastion
  Bastion -->|"SSH :22"| Compute
  User -->|"HTTP :80"| IGW --> ALB
  ALB -->|" :8000 "| Compute
  Compute -->|"outbound packages / dataset"| NAT --> IGW
```

**Vì sao tách như vậy**

| Thành phần | Vai trò |
|---|---|
| **VPC + 2 AZ** | Cô lập mạng, ALB bắt buộc có subnet nhiều AZ |
| **Bastion** | Cửa SSH duy nhất; compute node không có public IP |
| **NAT Gateway** | Private subnet vẫn tải được data/package, không mở SSH ra internet |
| **Security groups** | ALB chỉ :80; Bastion chỉ :22; compute chỉ nhận SSH từ Bastion và :8000 từ ALB |
| **IAM instance profile** | Máy tính toán không nhét sẵn access key trong disk image |
| **User data** | Bootstrap Python, LightGBM, scikit-learn ngay khi máy lên |

---

## Kết quả đã chạy thật trên AWS

Workload CPU + LightGBM đã train trên Compute Node (`ip-10-0-10-31`), region `us-east-1`. Số liệu lấy từ [`evidence/benchmark_result.json`](evidence/benchmark_result.json).

| Metric | Giá trị |
|---|---|
| Dataset | 284,807 hàng × 31 cột |
| Train / Val / Test | 182,276 / 45,569 / 56,962 (stratified, `random_state=42`) |
| Load data | ~2.07 s |
| Training | ~3.49 s |
| Best iteration | 88 |
| **AUC-ROC** | **0.918** |
| Accuracy | 0.979 *(không dùng làm tiêu chí — data lệch lớp)* |
| Recall (fraud) | 0.857 |
| Precision / F1 | 0.066 / 0.122 *(ngưỡng 0.5 + `scale_pos_weight` ≈ 578)* |
| Latency 1 hàng | ~1.73 ms |
| Throughput 1,000 hàng | ~225,000 rows/s |

Model: `LGBMClassifier` trên CPU, `scale_pos_weight = n_normal / n_fraud` trên tập train — **không SMOTE**, giữ nguyên phân phối giao dịch gốc.

![Benchmark trên Compute Node](evidence/image.png)

---

## Công nghệ

- **IaC:** Terraform (AWS provider 5.x)
- **AWS:** VPC, Subnet, IGW, NAT Gateway, Route Table, Security Group, EC2, ALB, IAM Role
- **Compute mặc định:** Ubuntu 22.04, Python 3, LightGBM, pandas, scikit-learn
- **Tuỳ chọn:** GPU `g4dn.xlarge`, Docker, vLLM, model `google/gemma-4-E2B-it`
- **Cùng pattern trên cloud khác:** GCP (`terraform-gcp/`), Azure / OCI trong hướng dẫn

---

## Cấu trúc repo

```text
.
├── README.md                 ← bạn đang đọc: tầm nhìn dự án + kiến trúc
├── README_aws.md             ← hướng dẫn triển khai AWS (giữ nguyên)
├── README_gcp.md             ← hướng dẫn GCP (giữ nguyên)
├── README_other_clouds.md    ← Azure / Oracle Cloud (giữ nguyên)
├── benchmark.py              ← train + đo LightGBM trên Compute Node
├── evidence/                 ← JSON metric + screenshot lần chạy thật
│   ├── benchmark_result.json
│   └── image.png
├── terraform/                ← hạ tầng AWS
│   ├── main.tf
│   ├── variables.tf
│   ├── outputs.tf
│   ├── providers.tf
│   ├── user_data_cpu.sh
│   └── user_data_gpu.sh
└── terraform-gcp/            ← hạ tầng GCP tương đương
```

Hướng dẫn từng bước (IAM least-privilege, `aws configure`, `terraform apply`, SSH qua Bastion, Kaggle, dọn tài nguyên) **không viết lại ở đây** — xem:

- [Triển khai trên AWS](README_aws.md)
- [Triển khai trên GCP](README_gcp.md)
- [Azure và Oracle Cloud](README_other_clouds.md)

---

## Chạy nhanh (AWS)

```bash
cd terraform
ssh-keygen -t rsa -b 4096 -f lab-key -N ""
terraform init
terraform apply
```

Outputs quan trọng: `bastion_public_ip`, `gpu_private_ip` (IP private của compute node). SSH jump qua Bastion, train:

```bash
cd ~/ml-benchmark
python3 benchmark.py
```

Bật GPU + LLM (cần quota G/VT và Hugging Face token):

```bash
export TF_VAR_enable_gpu=true
export TF_VAR_hf_token="hf_..."
terraform apply
```

**Destroy ngay sau khi xong.** NAT Gateway tính phí theo giờ dù máy CPU nhỏ.

```bash
terraform destroy
```

---

## Thiết kế đáng nhớ

1. **Least privilege từ IAM user**, không dùng root key cho Terraform.
2. **Private compute** — train/inference không lộ public IP.
3. **Một biến `enable_gpu`** đổi CPU LightGBM ↔ GPU vLLM, không fork hai stack mạng.
4. **Đo thứ có ý nghĩa với fraud:** AUC và Recall, không khoe Accuracy.
5. **Chi phí hữu hình:** CPU flow khoảng ~$0.10/giờ ở `us-east-1` (EC2 + NAT + ALB). Tắt là một phần của thiết kế, không phải bước phụ.

---

## Tác giả

Dự án cá nhân của [Dung092005](https://github.com/Dung092005) — tập trung hạ tầng cloud cho workload phát hiện gian lận.
