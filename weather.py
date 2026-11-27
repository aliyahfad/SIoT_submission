import openmeteo_requests

openmeteo = openmeteo_requests.Client()

LAT = 51.571297
LON = -0.2228664

url = "https://api.open-meteo.com/v1/forecast?latitude=51.5532&longitude=-0.1226&current=temperature_2m,precipitation,apparent_temperature,weather_code,wind_speed_10m&timezone=auto"
params = {
	"latitude": LAT,
	"longitude": LON,
	"current": ["temperature_2m", "precipitation", "apparent_temperature", "weather_code", "wind_speed_10m"],
}

responses = openmeteo.weather_api(url, params=params)

