from fastapi import FastAPI 
from pydantic import BaseModel
from pymongo import MongoClient
import pandas as pd
import json
from transformers import pipeline


client=MongoClient("mongodb://localhost:27017/")
database=client["supply_chain_db"]
collection=database["sales_data"]

sentiment_analyzer=pipeline("sentiment-analysis")

app=FastAPI()

@app.get("forest/{product_id}")
def forecasting(product_id:str):
    data=list(collection.find({"product_id":product_id}))
    if not data:
        return{"error":"product ID Not found"}
    df=pd.DataFrame(data)
    df["date"]=pd.to_datetime(df["date"])
    df_prf=df[["date","sales-quantity"]].rename(columns={"date":"ds","sales_quantity":"y"})

    model=Prophet()
    model.fit(df_prf)

    future=model.make_future_dataframe(periods=30)
    forecast=model.predict(future)

    result=forecast[["ds","yhat","yhat_lower","yhat_upper"]].tail(30)

    return json.load(result.to_json(orient="records",data_format="iso"))

@app.get("/inventory/{product_id}")
def inventory(product_id:str):
    data=list(collection.find({"product_id":product_id}))
    if not data:
        return {"error":"Onnum ella poda"}
    df=pd.DataFrame(data)
    df["date"]=pd.to_datetime(df["date"])
    df_prf=df[["date","sales-quantity"]].rename(columns={"date":"ds","sales_quantity":"y"})

    model=Prophet()
    model.fit(df_prf)
    future=model.make_future_dataframe(periods=30)
    forecast=model.predict(future)

    lead_days=5
    next_30d=forecast.tail(30)
    safety_stock=next_30d["yhat"].std()*1.65
    avg_daily=next_30d["yhat"].mean()
    cur_qua=int(df.iloc[-1]["inventory_level"])
    rsp=(avg_daily*lead_days)+safety_stock

    needed_quantity=rsp-cur_qua
    reorder_qua=max(0,needed_quantity)

    return{
        "Product Id":product_id,
        "Current Quantity":cur_qua,
        "Daily Avg":avg_daily,
        "Reorder Quantity":reorder_qua
    }

@app.post("/analysis")
def analysis(text:str):
    result=sentiment_analyzer(text)
    label=result[0]['label']
    if label=="POSITIVE":
        fd="The stock demand is achieved"
    else:
        fd="Keep monitoring "
    return{
        "text":text,
        "sentiment":label,
        "Statement":fd
    }

