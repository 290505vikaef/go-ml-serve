package main

func main() {
	http.HandleFunc("/infer", handler)
	http.ListenAndServe(":8080", nil)
}
