from pymilvus import connections, db, utility

# Thông tin cấu hình
ENDPOINT = "https://in05-9a8ff481699a30e.serverless.aws-eu-central-1.cloud.zilliz.com/" # Thay bằng Endpoint của bạn
TOKEN = "7f0aba90211fbaa9dbd686cacbbd61138f3c94701689256bbf1e8f8b38a593c916bb087796ce3dd0e1e10ad91a6482441c49d90b"                         # Thay bằng Token của bạn

def test_milvus_connection():
    try:
        print(f"Đang kết nối tới Milvus tại: {ENDPOINT}...")
        
        # Thiết lập kết nối
        connections.connect(
            alias="default",
            uri=ENDPOINT,
            token=TOKEN,
            secure=True  # Luôn để True khi dùng Cloud/Token
        )
        
        print("✅ Kết nối thành công!")
        
        # Kiểm tra danh sách Collection để xác nhận quyền truy cập
        collections = utility.list_collections()
        print(f"Dòng dữ liệu hiện có: {collections}")
        
    except Exception as e:
        print(f"❌ Kết nối thất bại: {e}")
    finally:
        # Ngắt kết nối sau khi test xong
        connections.disconnect("default")

if __name__ == "__main__":
    test_milvus_connection()