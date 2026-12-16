# project name : website assistant using RAG

# in this project, menstion the URL of any website, this project will help to answer 
# any question related to that web link


import streamlit as st

from rag import process_urls, generate_answer # importing the process_urls function from user defined rang modules


st.title("Website Assistant using RAG")

url1 = st.sidebar.text_input("webpage-1 link")
url2 = st.sidebar.text_input("webpage-2 link")
url3 = st.sidebar.text_input("webpage-3 link")


process_url_button = st.sidebar.button("Process URLs")

placeholder = st.empty() # reserve some space on the page to write the content


# click button to start processing URLs

if process_url_button:
    urls = [url1, url2, url3] # storing urls in a list together

    # process the urls
    # here  process urls function will process the data on the given data

    for status in process_urls(urls): 
        placeholder.text(status)

query = placeholder.text_input("Enter Query")

# 1 .based upon question extract the data from chromdb
# 2. send the data and question to llm for processing
# 3. show the final results

if query:
    answer = generate_answer(query)
    
    st.subheader("Answer")
    st.write(answer)


                                    



