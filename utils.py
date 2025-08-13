import pandas as pd
import numpy as np
import emoji
import collections
import regex
import re
import nltk
from nltk.corpus import stopwords
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from io import BytesIO
import base64
import plotly.express as px

def startsWithDateAndTime(s):
    pattern = r'^\d{1,2}/\d{1,2}/\d{2,4},\s\d{1,2}:\d{2}\s[ap]\.\s?m\.'
    return bool(re.match(pattern, s))

def findAuthor(s):
    patterns = [
        r'([\w]+);',
        r'([\w]+[\s]+[\w]+);',
        r'([\w]+[\s]+[\w]+[\s]+[\w]+.*);',
        r'(\+52 1 \d{3} \d{3} \d{4}):',
        r'([\w]+)[\u263a-\U0001f909]:',
        r'([\w]+[\s]+[0-9]+):'
    ]
    pattern = '^' + '|'.join(patterns)
    result = re.match(pattern, s)
    if result:
        return True
    return False

def getDataPoint(line):
    pattern = re.compile(
        r'^(\d{1,2}/\d{1,2}/\d{2,4}),\s(\d{1,2}:\d{2}\s[ap]\.\s?m\.)\s-\s(.*?):\s(.*)$'
    )
    match = pattern.match(line)
    if match:
        date = match.group(1)
        time = match.group(2)
        author = match.group(3)
        message = match.group(4)
        return date, time, author, message
    else:
        return None, None, None, None

def process_whatsapp_file(filepath):
    parsedData = []
    with open(filepath, encoding='utf-8') as fp:
        fp.readline()
        messageBuffer = []
        date, time, author = None, None, None
        
        while True:
            line = fp.readline()
            if not line:
                if len(messageBuffer) > 0 and date and time and author:
                    parsedData.append([date, time, author, ' '.join(messageBuffer)])
                break
            
            line = line.strip()
            
            if startsWithDateAndTime(line):
                if len(messageBuffer) > 0 and date and time and author:
                    parsedData.append([date, time, author, ' '.join(messageBuffer)])
                    messageBuffer.clear()
                
                date, time, author, message = getDataPoint(line)
                if message:
                    messageBuffer.append(message)
            else:
                messageBuffer.append(line)
    
    df = pd.DataFrame(parsedData, columns=['Date', 'Time', 'Author', 'Message'])
    df['Date'] = pd.to_datetime(df['Date'], dayfirst=True, errors='coerce')
    df['Author'] = df['Author'].astype(str).str.strip()
    df['Message'] = df['Message'].astype(str).str.strip()
    df = df.dropna()
    
    df['Message'] = df['Message'].str.lower()
    df['Author'] = df['Author'].str.lower()
    df['Message'] = df['Message'].str.replace('(a[i])(ja)+(a[j])', 'jaja', regex=True)
    
    def split_count(text):
        emoji_list = []
        data = regex.findall(r'\X', text)
        for word in data:
            if any(char in emoji.EMOJI_DATA for char in word):
                emoji_list.append(word)
        return emoji_list
    
    df['emoji'] = df['Message'].apply(split_count)
    df['Word_Count'] = df['Message'].str.split().str.len()
    
    URLPATTERN = r'(https?://\S+)'
    df['urlcount'] = df['Message'].apply(lambda x: re.findall(URLPATTERN, x)).str.len()
    
    return df

def calculate_stats(df):
    stats = {}
    
    stats['total_messages'] = df.shape[0]
    stats['media_messages'] = df[df['Message'] == '<multimedia omitido>'].shape[0]
    stats['emojis'] = sum(df['emoji'].str.len())
    stats['links'] = np.sum(df['urlcount'])
    stats['total_words'] = len(" ".join(df['Message']).split())
    stats['unique_emojis'] = len(list(set([emoji for sublist in df.emoji for emoji in sublist])))
    
    authors = df.Author.unique()
    stats['authors'] = {}
    
    for author in authors:
        req_df = df[df["Author"] == author]
        author_stats = {
            'messages': req_df.shape[0],
            'words_per_message': round(np.sum(req_df['Word_Count']) / req_df.shape[0], 2),
            'media': req_df[req_df['Message'] == '<multimedia omitido>'].shape[0],
            'emojis': sum(req_df['emoji'].str.len()),
            'links': req_df['urlcount'].sum()
        }
        stats['authors'][author] = author_stats
    
    nltk.download('stopwords')
    STOPWORDS = set(stopwords.words('spanish'))
    STOPWORDS.update(set([
        "si", "multimedia", "omitido", "ra", "ga", "na", "ani", "em", "ki",
        "ah", "ha", "la", "eh", "ne", "le"
    ]))
    
    stats['top_words'] = {}
    for author in authors:
        mensajes = " ".join(df[df['Author'] == author]['Message'])
        palabras = re.findall(r'\w+', mensajes.lower(), flags=re.UNICODE)
        palabras_filtradas = [p for p in palabras if p not in STOPWORDS and len(p) > 2]
        top_palabras = collections.Counter(palabras_filtradas).most_common(10)
        stats['top_words'][author] = top_palabras
    
    df['Length'] = df['Message'].str.len()
    stats['longest_messages'] = df.sort_values(by='Length', ascending=False)[['Author', 'Message', 'Length']].head(5).to_dict('records')
    stats['shortest_messages'] = df.sort_values(by='Length', ascending=True)[['Author', 'Message', 'Length']].head(5).to_dict('records')
    
    df['DateTime'] = pd.to_datetime(df['Date'].dt.strftime('%Y-%m-%d') + ' ' + df['Time'], errors='coerce')
    df['ResponseTime'] = df['DateTime'].diff().dt.total_seconds()
    
    stats['response_times'] = {}
    for author in authors:
        tiempos = df[df['Author'] == author]['ResponseTime'].dropna()
        tiempos = tiempos[tiempos > 0]
        promedio = tiempos.mean() / 60
        stats['response_times'][author] = round(promedio, 2)
    
    equilibrio = df.groupby(['Date', 'Author']).size().unstack(fill_value=0)
    equilibrio['Diferencia'] = abs(equilibrio.iloc[:,0] - equilibrio.iloc[:,1])
    stats['balanced_days'] = equilibrio.sort_values(by='Diferencia').head(5).to_dict('records')
    
    return stats

def generate_graphs(df):
    graphs = {}
    
    # WordCloud
    STOPWORDS = set(stopwords.words('spanish'))
    STOPWORDS.update(set([
        "si", "multimedia", "omitido", "ra", "ga", "na", "ani", "em", "ki",
        "ah", "ha", "la", "eh", "ne", "le"
    ]))
    
    text = " ".join(review for review in df.Message)
    wordcloud = WordCloud(stopwords=STOPWORDS, background_color="white", max_words=80).generate(text)
    
    plt.figure(figsize=(10, 5))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis("off")
    
    img_buffer = BytesIO()
    plt.savefig(img_buffer, format='png')
    img_buffer.seek(0)
    graphs['wordcloud'] = base64.b64encode(img_buffer.read()).decode('utf-8')
    plt.close()
    
    # Gráfico de mensajes por fecha
    date_df = df.groupby("Date").size().reset_index(name='MessageCount')
    fig = px.line(date_df, x="Date", y="MessageCount", title='Número de mensajes a lo largo del tiempo')
    fig.update_xaxes(nticks=20)
    graphs['messages_over_time'] = fig.to_html(full_html=False)
    
    # Top 10 fechas con más mensajes
    top_dates = df['Date'].value_counts().head(10).sort_values()
    plt.figure(figsize=(10, 5))
    top_dates.plot.bar(color='#F97A00')
    plt.xlabel('Número de mensajes')
    plt.ylabel('Fecha')
    plt.title('Top 10 fechas con más mensajes')
    plt.tight_layout()
    
    img_buffer = BytesIO()
    plt.savefig(img_buffer, format='png')
    img_buffer.seek(0)
    graphs['top_dates'] = base64.b64encode(img_buffer.read()).decode('utf-8')
    plt.close()
    
    # Distribución por día de la semana
    def dayofweek(i):
        dias = ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"]
        return dias[i]
    
    day_df = pd.DataFrame(df["Message"])
    day_df['day_of_date'] = df['Date'].dt.weekday
    day_df['day_of_date'] = day_df['day_of_date'].apply(dayofweek)
    day_df["messagecount"] = 1
    
    day = day_df.groupby("day_of_date").sum().reset_index()
    dias_ordenados = ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"]
    day['day_of_date'] = pd.Categorical(day['day_of_date'], categories=dias_ordenados, ordered=True)
    day = day.sort_values("day_of_date")
    
    fig = px.line_polar(day, r="messagecount", theta='day_of_date', line_close=True)
    fig.update_traces(fill='toself')
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, day["messagecount"].max() + 500]
            )
        ),
        title="Distribución de mensajes por día de la semana",
        showlegend=False  # Corregido aquí
    )
    graphs['weekday_distribution'] = fig.to_html(full_html=False)
    
    # Distribución de emojis
    total_emojis_list = [a for b in df.emoji for a in b]
    emoji_dict = dict(collections.Counter(total_emojis_list))
    emoji_sorted = sorted(emoji_dict.items(), key=lambda x: x[1], reverse=True)
    emoji_df = pd.DataFrame(emoji_sorted, columns=['emoji', 'count'])
    
    if not emoji_df.empty:
        fig = px.pie(  # Corregido aquí
            emoji_df,
            values='count',
            names='emoji',
            title='Distribución de Emojis'
        )
        fig.update_traces(textposition='inside', textinfo='percent+label')
        graphs['emoji_distribution'] = fig.to_html(full_html=False)
    else:
        graphs['emoji_distribution'] = "<p>No se encontraron emojis en el chat</p>"
    
    return graphs