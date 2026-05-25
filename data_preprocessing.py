import string # used for preprocessing
import re # used for preprocessing
import nltk # the Natural Language Toolkit, used for preprocessing
import numpy as np # used for managing NaNs
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords # used for preprocessing
from nltk.stem import WordNetLemmatizer # used for preprocessing
from corpus_loader import IndexedCorpusDataset
from config import Config

nltk.download('stopwords')
nltk.download('wordnet')

#### YOUR CODE HERE ####
# Load dữ liệu từ IndexedCorpusDataset
corpus_dataset = IndexedCorpusDataset(Config.CORPUS_FILE)
pmids = list(corpus_dataset.index.keys())
num_docs = len(pmids)

print(f"Số lượng documents trong corpus: {num_docs}")

print("\n" + "="*50)
print("MỘT VÀI DOCUMENTS MẪU:")
print("="*50)

sample_size = min(5, num_docs)
for i in range(sample_size):
    doc = corpus_dataset.__getitembyid__(pmids[i])
    print(f"\nDocument {i+1}:")
    print(f"{doc}")
    print("-" * 50)

print(f"- Tổng số documents: {num_docs}")
#### END YOUR CODE #####
# clean text
def clean_text(text):
    #### YOUR CODE HERE ####
    import re
    from unidecode import unidecode
    # Chuyển Unicode thành ASCII gần nhất
    text = unidecode(text)  # "Lycée" → "Lycee", "شره خور" → "shrh khwr"
    cleaned = re.sub(r'[^A-Za-z(),!?\'\` ]', '', text)
    return cleaned
    #### END YOUR CODE #####

# make all text lowercase
#### YOUR CODE HERE ####
def text_lowercase(text):
    return text.lower()
#### END YOUR CODE #####

# remove punctuation
def remove_punctuation(text):
    #### YOUR CODE HERE ####
    import re
    import string
    # Loại bỏ tất cả dấu câu bằng regex
    return re.sub(r'[' + re.escape(string.punctuation) + ']', '', text)
    #### END YOUR CODE #####

# tokenize
def tokenize(text):
    #### YOUR CODE HERE ####
    # Chia văn bản theo khoảng trắng thành list các từ
    tokens = text.split()
    return tokens
    #### END YOUR CODE #####

# remove stopwords
stop_words = set(stopwords.words('english'))
#### YOUR CODE HERE ####
def remove_stopwords(text):
    # Loại bỏ các từ có trong stop_words
    filtered_tokens = [word for word in text if word.lower() not in stop_words]
    return filtered_tokens
#### END YOUR CODE #####

# lemmatize
lemmatizer = WordNetLemmatizer()
#### YOUR CODE HERE ####

def lemmatize(text):
    lemmatized_tokens = [lemmatizer.lemmatize(word) for word in text]
    return lemmatized_tokens
#### END YOUR CODE #####


def preprocessing(text):
#### YOUR CODE HERE ####
    # Bước 1: Làm sạch text (loại bỏ digits, giữ lại A-Za-z(),!?\'\`)
    text = clean_text(text)

    # Bước 2: Chuyển thành lowercase
    text = text_lowercase(text)

    # Bước 3: Loại bỏ dấu câu
    text = remove_punctuation(text)

    # Bước 4: Tokenization (chia thành các từ)
    tokens = tokenize(text)

    # Bước 5: Loại bỏ stopwords
    tokens = remove_stopwords(tokens)

    # Bước 6: Lemmatization
    tokens = lemmatize(tokens)

    return tokens

#### END YOUR CODE #####

#### YOUR CODE HERE ####

# Tạo danh sách document text từ IndexedCorpusDataset
# Mỗi document có định dạng: [CLS] <title> [SEP] <text> [SEP]
docs = [corpus_dataset.__getitembyid__(pmid) for pmid in pmids]

# Preprocessing cho tất cả documents
print("Đang xử lý preprocessing cho tất cả documents...")
preprocessed_docs = []

for i, doc in enumerate(docs):
    processed_tokens = preprocessing(doc)
    preprocessed_docs.append(processed_tokens)

    if (i + 1) % 500 == 0:
        print(f"Đã xử lý {i + 1}/{len(docs)} documents")

print(f"\nHoàn thành! Đã xử lý {len(docs)} documents.")

print("\n" + "="*60)
print("VÍ DỤ KẾT QUẢ PREPROCESSING:")
print("="*60)

sample_preview = min(3, len(docs))
for i in range(sample_preview):
    print(f"\n--- Document {i+1} ---")
    print("Original:")
    print(docs[i][:150] + "...")
    print("\nAfter preprocessing:")
    print(preprocessed_docs[i][:10])
    print("-" * 40)

# Thống kê đơn giản
total_tokens_before = sum(len(doc.split()) for doc in docs)
total_tokens_after = sum(len(tokens) for tokens in preprocessed_docs)

print(f"\n--- THỐNG KÊ ---")
print(f"Tổng số documents: {len(docs):,}")
print(f"Tokens trước preprocessing: {total_tokens_before:,}")
print(f"Tokens sau preprocessing: {total_tokens_after:,}")
