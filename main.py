from fastapi import FastAPI
import uvicorn
from pydantic import BaseModel
import torch
import torch.nn as nn
from torchtext.data import get_tokenizer
from googletrans import Translator

classes = {
    0: 'World',
    1: 'Sports',
    2: 'Business',
    3: 'Sci/Tech'
}


class CheckNews(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, 64)
        self.lstm = nn.LSTM(64, 128, batch_first=True)
        self.lin = nn.Linear(128, 4)

    def forward(self, x):
        x = self.emb(x)
        _, (h, c) = self.lstm(x)
        h = h[-1]  # (batch, 128)
        x = self.lin(h)  # (batch, 4)
        return x


vocab = torch.load('news_vocab.pth')
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = CheckNews(len(vocab))
model.load_state_dict(torch.load('model_news.pth', map_location=device))
model.to(device)
model.eval()

news_app = FastAPI()

tokenizer = get_tokenizer('basic_english')

def change_audio(text):
    return [vocab[i] for i in tokenizer(text)]

class TextSchem(BaseModel):
    word: str

translator = Translator()

@news_app.post('/predict')
async def check_text(text: TextSchem):
    translated_text_obj = await translator.translate(text.word, dest='en')
    translated_text = translated_text_obj.text
    # translated_text = await translator.translate(text.word, dest='en')

    num_text = torch.tensor(change_audio(translated_text)).unsqueeze(0).to(device)

    with torch.no_grad():
        pred = model(num_text)
        result = torch.argmax(pred, dim=1).item()
        return {'class': classes[result], 'translated_text': translated_text}

if __name__ == '__main__':
    uvicorn.run(news_app, host='127.0.0.1', port=8000)