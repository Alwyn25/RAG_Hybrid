document.addEventListener('DOMContentLoaded', () => {
    const fileUploadInput = document.getElementById('fileUpload');
    const uploadButton = document.getElementById('uploadButton');
    const uploadStatusDiv = document.getElementById('uploadStatus');

    const chatQueryInput = document.getElementById('chatQueryInput');
    const docIdInput = document.getElementById('docIdInput'); // Input for optional doc_id
    const sendQueryButton = document.getElementById('sendQueryButton');
    const chatHistoryDiv = document.getElementById('chatHistory');

    const answerPreviewSpan = document.getElementById('answerPreview');
    const inputTokensSpan = document.getElementById('inputTokens');
    const outputTokensSpan = document.getElementById('outputTokens');
    const contextPreviewSpan = document.getElementById('contextPreview');

    // --- File Upload Logic ---
    if (uploadButton) {
        uploadButton.addEventListener('click', async () => {
            const file = fileUploadInput.files[0];
            if (!file) {
                uploadStatusDiv.textContent = 'Please select a file to upload.';
                uploadStatusDiv.style.color = 'red';
                return;
            }

            uploadStatusDiv.textContent = 'Uploading...';
            uploadStatusDiv.style.color = 'blue';

            const formData = new FormData();
            formData.append('file', file);

            try {
                const response = await fetch('/upload_document/', {
                    method: 'POST',
                    body: formData,
                });

                const result = await response.json();

                if (response.ok) {
                    uploadStatusDiv.textContent = `File '${result.filename}' uploaded successfully. Preview: ${result.extracted_text_preview || result.message}`;
                    uploadStatusDiv.style.color = 'green';
                    // Optionally, set the docIdInput if a single doc is uploaded
                    if (result.filename) {
                        docIdInput.value = result.filename;
                    }
                } else {
                    uploadStatusDiv.textContent = `Error: ${result.detail || 'Upload failed.'}`;
                    uploadStatusDiv.style.color = 'red';
                }
            } catch (error) {
                console.error('Upload error:', error);
                uploadStatusDiv.textContent = 'Upload failed. See console for details.';
                uploadStatusDiv.style.color = 'red';
            }
        });
    }

    // --- Chat Logic ---
    async function handleSendQuery() {
        const query = chatQueryInput.value.trim();
        const docId = docIdInput.value.trim(); // Get doc_id from its input field

        if (!query) {
            alert('Please enter a query.');
            return;
        }

        // Display user message in chat history
        appendMessage('User', query);
        chatQueryInput.value = ''; // Clear input

        try {
            const payload = { query };
            if (docId) {
                payload.doc_id = docId;
            }

            const response = await fetch('/chat/', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify(payload),
            });

            const result = await response.json();

            if (response.ok) {
                appendMessage('Bot', result.answer || 'No answer received.');
                // Update chat info section
                answerPreviewSpan.textContent = result.answer ? result.answer.substring(0, 100) + (result.answer.length > 100 ? '...' : '') : '-';
                inputTokensSpan.textContent = result.llm_input_tokens !== undefined ? result.llm_input_tokens : '-';
                outputTokensSpan.textContent = result.llm_output_tokens !== undefined ? result.llm_output_tokens : '-';
                contextPreviewSpan.textContent = result.retrieved_context_preview || '-';
                if (result.warning) {
                    appendMessage('System', `Warning: ${result.warning}`, 'system-message');
                }

            } else {
                const errorMessage = `Error: ${result.detail || 'Failed to get chat response.'}`;
                appendMessage('Bot', errorMessage, 'error-message');
                answerPreviewSpan.textContent = '-';
                inputTokensSpan.textContent = '-';
                outputTokensSpan.textContent = '-';
                contextPreviewSpan.textContent = errorMessage;
            }
        } catch (error) {
            console.error('Chat error:', error);
            const errorMessage = 'Failed to get chat response. See console for details.';
            appendMessage('Bot', errorMessage, 'error-message');
            contextPreviewSpan.textContent = errorMessage;
        }
    }

    if (sendQueryButton) {
        sendQueryButton.addEventListener('click', handleSendQuery);
    }

    if (chatQueryInput) {
        chatQueryInput.addEventListener('keypress', (event) => {
            if (event.key === 'Enter') {
                handleSendQuery();
            }
        });
    }

    function appendMessage(sender, message, type = '') {
        const messageDiv = document.createElement('div');
        messageDiv.classList.add('chat-message');

        if (type === 'error-message') {
            messageDiv.style.color = 'red';
            messageDiv.style.backgroundColor = '#ffebee'; // Light red background for errors
        } else if (type === 'system-message') {
             messageDiv.style.fontStyle = 'italic';
             messageDiv.style.backgroundColor = '#fff9c4'; // Light yellow for system messages
        } else if (sender === 'User') {
            messageDiv.classList.add('user-message');
        } else {
            messageDiv.classList.add('bot-message');
        }

        // Sanitize message text before adding to DOM to prevent XSS
        // A more robust sanitizer might be needed for production.
        const textNode = document.createTextNode(`${sender}: ${message}`);
        messageDiv.appendChild(textNode);

        chatHistoryDiv.appendChild(messageDiv);
        chatHistoryDiv.scrollTop = chatHistoryDiv.scrollHeight; // Scroll to bottom
    }
});
