package main

import (
	"encoding/json"
	"log"
	"net/http"
	"strings"

	ort "github.com/yalue/onnxruntime_go"
)

type Request struct {
	Text string `json:"text"`
}

type Response struct {
	Sentiment string  `json:"sentiment"`
	Score     float32 `json:"score"`
}

// Фиксированная длина последовательности — упрощение для демо.
const seqLen = 16

func init() {
	ort.SetSharedLibraryPath("/usr/local/lib/libonnxruntime.so")
	if err := ort.InitializeEnvironment(); err != nil {
		log.Fatal("Failed to init ONNX runtime: ", err)
	}
	log.Println("ONNX Runtime initialized")
}

// ВАЖНО: это ЗАГЛУШКА, а не настоящая токенизация.
// Реальная модель ждёt ID токенов из её собственного словаря (vocab.txt),
// а не хеши слов. Пайплайн заработает и вернёт ответ, но качество
// предсказаний будет случайным, пока не подключим настоящий токенизатор.
func simpleTokenize(text string) (ids []int64, mask []int64) {
	words := strings.Fields(text)
	ids = make([]int64, seqLen)
	mask = make([]int64, seqLen)
	for i := 0; i < seqLen; i++ {
		if i < len(words) {
			ids[i] = int64(hashWord(words[i]) % 30000)
			mask[i] = 1
		}
	}
	return ids, mask
}

func hashWord(s string) int {
	h := 0
	for _, c := range s {
		h = 31*h + int(c)
	}
	if h < 0 {
		h = -h
	}
	return h
}

func handler(w http.ResponseWriter, r *http.Request) {
	var req Request
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, "invalid request", http.StatusBadRequest)
		return
	}

	ids, mask := simpleTokenize(req.Text)
	shape := ort.NewShape(1, seqLen)

	inputIDs, err := ort.NewTensor(shape, ids)
	if err != nil {
		http.Error(w, "tensor error (input_ids): "+err.Error(), 500)
		return
	}
	defer inputIDs.Destroy()

	attnMask, err := ort.NewTensor(shape, mask)
	if err != nil {
		http.Error(w, "tensor error (attention_mask): "+err.Error(), 500)
		return
	}
	defer attnMask.Destroy()

	// Модель бинарной классификации: логиты для NEGATIVE/POSITIVE.
	outputShape := ort.NewShape(1, 2)
	output, err := ort.NewEmptyTensor[float32](outputShape)
	if err != nil {
		http.Error(w, "tensor error (output): "+err.Error(), 500)
		return
	}
	defer output.Destroy()

	// NewAdvancedSession, а не NewSession — потому что входы (int64)
	// и выход (float32) у нас разных типов.
	session, err := ort.NewAdvancedSession(
		"model.onnx",
		[]string{"input_ids", "attention_mask"},
		[]string{"logits"},
		[]ort.Value{inputIDs, attnMask},
		[]ort.Value{output},
		nil,
	)
	if err != nil {
		// Если тут ругается на неверные имена входов/выходов — модель
		// ждёт другие названия. Текст ошибки обычно их перечисляет.
		http.Error(w, "session error: "+err.Error(), 500)
		return
	}
	defer session.Destroy()

	if err := session.Run(); err != nil {
		http.Error(w, "inference error: "+err.Error(), 500)
		return
	}

	logits := output.GetData()
	sentiment := "NEGATIVE"
	if logits[1] > logits[0] {
		sentiment = "POSITIVE"
	}

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(Response{Sentiment: sentiment, Score: logits[1]})
}

func main() {
	http.HandleFunc("/infer", handler)
	log.Println("Go ONNX server on :8080")
	log.Fatal(http.ListenAndServe(":8080", nil))
}
