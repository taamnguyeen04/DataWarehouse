Báo cáo Chuẩn ETL: Quy trình xử lý Corpus JSONL → BM25 → Vector Embedding → Milvus

1. Bối cảnh và Mục tiêu hệ thống

Trong hệ thống truy hồi tài liệu y sinh, dữ liệu corpus ban đầu ở dạng JSONL chưa thể dùng trực tiếp cho bài toán tìm kiếm ngữ nghĩa. Do đó, kiến trúc xử lý cần tuân thủ tư duy ETL để đảm bảo: (i) dữ liệu nhất quán, (ii) pipeline có thể mở rộng, và (iii) đầu ra sẵn sàng cho cả truy hồi lexical (BM25) lẫn semantic (vector search).

Mục tiêu thực thi trong project:
- Chuẩn hóa dữ liệu từ `Config.CORPUS_FILE` trong [config.py](config.py).
- Xử lý trường `paper['title']` và `paper['text']` trước khi hợp nhất thành chuỗi mô hình.
- Tạo biểu diễn tài liệu cho BM25 và embedding.
- Lưu vector vào Milvus để phục vụ ANN retrieval hiệu năng cao.

--------------------------------------------------------------------------------

2. Kiến trúc ETL tổng thể trong project

Luồng xử lý thực tế có thể mô tả như sau:
- Extract: đọc corpus JSONL + ánh xạ `pmid -> offset` từ [corpus_loader.py](corpus_loader.py).
- Transform: làm sạch, chuẩn hóa, token-level transform cho `title/text`, sau đó ghép chuẩn `[CLS] title [SEP] text [SEP]`.
- Load: nạp `{pmid, embedding}` vào collection Milvus bằng [insert_to_milvus.py](insert_to_milvus.py).

Song song đó, BM25 dùng cùng dữ liệu đã transform để tạo nhánh retrieval lexical, còn [retrieve.py](retrieve.py) dùng embedding + Milvus và có thể rerank Cross-Encoder.

--------------------------------------------------------------------------------

3. E — Extract (Trích xuất dữ liệu)

3.1 Nguồn và cấu hình
- Nguồn chính: `corpus.jsonl` tại `Config.CORPUS_FILE` trong [config.py:5](config.py#L5).
- Mỗi bản ghi kỳ vọng có tối thiểu: `_id` (hoặc pmid tương đương), `title`, `text`.

3.2 Cơ chế đọc tối ưu
Trong [corpus_loader.py](corpus_loader.py), class `IndexedCorpusDataset` thực hiện:
- `_build_index()` quét file một lần, lưu offset theo `_id`.
- `_save_index()` / `_load_index()` ghi-đọc index nhị phân (`pickle`).
- `__getitembyid__(pmid)` seek thẳng đến offset để đọc đúng 1 dòng JSON.

Giá trị ETL:
- Tránh load toàn bộ corpus vào RAM.
- Tăng tốc truy hồi nội dung tài liệu ở pha transform/rerank.

--------------------------------------------------------------------------------

4. T — Transform (Trọng tâm)

Đây là pha quan trọng nhất vì quyết định trực tiếp chất lượng BM25, embedding, và độ ổn định truy hồi.

4.1 Mục tiêu Transform
- Loại nhiễu ký tự trong văn bản y sinh.
- Đồng nhất chuẩn chữ thường và tokenization.
- Giảm từ không mang nhiều tín hiệu ngữ nghĩa (stopwords).
- Bảo toàn cấu trúc ngữ cảnh giữa tiêu đề và nội dung bằng token đặc biệt `[CLS]` / `[SEP]`.

4.2 Pipeline Transform chi tiết (đang chạy trong code)
Các hàm nằm trong [corpus_loader.py](corpus_loader.py):

(1) `_clean_text(text)`
- Regex giữ lại ký tự chữ cái và một số punctuation cơ bản, loại phần nhiễu ngoài tập cho phép.
- Tác dụng: giảm lỗi do ký tự đặc biệt/format lạ từ nguồn JSON gốc.

(2) `_text_lowercase(text)`
- Chuẩn hóa toàn bộ về lowercase.
- Tác dụng: giảm phân mảnh từ vựng (`Gene`, `gene`, `GENE` → cùng dạng).

(3) `_remove_punctuation(text)`
- Loại dấu câu bằng tập `string.punctuation`.
- Tác dụng: giảm token rời rạc không mang nghĩa truy hồi lõi.

(4) `_tokenize(text)`
- Tách theo whitespace.
- Tác dụng: tạo đơn vị xử lý cho bước lọc stopwords.

(5) `_remove_stopwords(tokens)`
- Lọc stopword tiếng Anh thông dụng.
- Tác dụng: tăng tỷ trọng tín hiệu thuật ngữ chuyên ngành trong vector hóa và BM25.

(6) `_lemmatize(tokens)`
- Hiện tại để pass-through (không biến đổi).
- Ý nghĩa vận hành: giữ pipeline đơn giản, tránh phụ thuộc NLP package/runtime; vẫn có điểm mở để nâng cấp sau.

4.3 Transform theo từng trường trước khi ghép
Điểm đã chỉnh theo yêu cầu nghiệp vụ:
- `preprocess_paper_fields(title, text)` xử lý riêng hai trường.
- Sau đó mới hợp nhất bằng `format_paper_text(title, text)` thành:
  `[CLS] <title_processed> [SEP] <text_processed> [SEP]`
- Hàm tổng hợp: `get_preprocessed_paper_text(paper)`.

Trong [corpus_loader.py](corpus_loader.py), `__getitembyid__` hiện trả về trực tiếp chuỗi đã qua transform field-level rồi mới ghép.

4.4 Chuẩn hóa Transform cho các tầng retrieval
Để tránh lệch dữ liệu giữa các tầng:
- BM25 nên index trên chính text đã transform.
- Bi-Encoder nên nhận đúng format đã transform như trên.
- Rerank (Cross-Encoder) trong [retrieve.py:206-241](retrieve.py#L206-L241) nên dùng cùng nguồn text đã transform để nhất quán scoring.

4.5 Rủi ro và điểm kiểm soát chất lượng trong Transform
- Rủi ro mất thông tin do làm sạch quá mạnh (ví dụ ký hiệu gene/protein đặc thù).
- Rủi ro biến dạng ngữ nghĩa nếu stopword list quá rộng.
- Rủi ro không đồng nhất giữa offline indexing và online serving.

Khuyến nghị kiểm soát:
- Theo dõi chênh lệch độ dài token trước/sau transform.
- Lưu mẫu kiểm định thủ công theo nhóm tài liệu bệnh hiếm.
- A/B test transform profile cho BM25 recall@k và nDCG@k.

--------------------------------------------------------------------------------

5. L — Load (Nạp dữ liệu vector vào Milvus)

Triển khai chính tại [insert_to_milvus.py](insert_to_milvus.py):

5.1 Schema và collection
- Collection: `pmc_papers_v2`.
- Trường khóa: `pmid` (`VARCHAR`, primary key).
- Trường vector: `embedding` (`FLOAT_VECTOR`, dim=768).

5.2 Index và tối ưu truy vấn
- Tạo index cho `embedding` (cấu hình hiện dùng `DISKANN`, metric `L2`).
- Mục tiêu: tối ưu ANN search khi dữ liệu tăng lớn.

5.3 Quy trình nạp batch
- Đọc các file JSONL đầu vào chứa `{pmid, embedding}`.
- Lọc trùng theo `pmid` bằng `filter_duplicates()`.
- Insert theo `BATCH_SIZE`, sau đó `flush()` đảm bảo persistence.
- Chạy song song nhiều file bằng `ThreadPoolExecutor`.

--------------------------------------------------------------------------------

6. BM25 trong kiến trúc hybrid retrieval

BM25 là nhánh lexical retrieval bổ trợ cho vector search:
- Bắt tốt exact/near-exact thuật ngữ y sinh.
- Tạo candidate set mạnh trước rerank.
- Có thể fusion với điểm vector để tăng recall ở ca bệnh hiếm.

Thực hành đề xuất:
- Dùng cùng output transform để build BM25 index.
- Query cũng áp transform tương tự trước khi tính BM25 score.

--------------------------------------------------------------------------------

7. Truy hồi online: Vector Search + Rerank

Trong [retrieve.py](retrieve.py):
1. Encode query bệnh nhân bằng Bi-Encoder (`encode_patient_description`).
2. Search top-k candidates trong Milvus theo `embedding`.
3. Nếu bật rerank:
   - Lấy text tài liệu theo `pmid` qua `IndexedCorpusDataset`.
   - Tính `cross_score` bằng Cross-Encoder.
   - Lọc `score_threshold`, sắp xếp và trả top-k cuối.

Điểm then chốt: dữ liệu tài liệu cấp cho rerank phải đồng nhất transform để điểm so sánh ổn định.

--------------------------------------------------------------------------------

8. Kết luận

Pipeline hiện tại đã đi đúng chuẩn ETL cho bài toán retrieval y sinh: trích xuất có chỉ mục, biến đổi có kiểm soát theo từng trường `title/text`, và nạp vector có schema/index rõ ràng trong Milvus. Phần Transform đã được đặt đúng vị trí chiến lược: xử lý dữ liệu trước khi ghép chuỗi mô hình, giúp đồng bộ chất lượng cho cả BM25, embedding search và rerank.

Trong các bước tiếp theo, nên ưu tiên chuẩn hóa benchmark cho Transform (recall/nDCG/MRR theo từng profile làm sạch) để chọn cấu hình tối ưu theo mục tiêu vận hành thực tế.