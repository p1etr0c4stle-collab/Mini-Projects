async function askQuestion() {
    const question = document.getElementById("userQ").value;
    const response = await fetch("/ask", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({question})
    });
    const data = await response.json();
    document.getElementById("answer").innerText = data.answer;
}
