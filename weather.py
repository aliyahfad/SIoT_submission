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

response = responses[0]
print(f"Coordinates: {response.Latitude()}°N {response.Longitude()}°E")
print(f"Elevation: {response.Elevation()} m asl")
print(f"Timezone difference to GMT+0: {response.UtcOffsetSeconds()}s")

# Process current data. The order of variables needs to be the same as requested.
current = response.Current()
current_temperature_2m = current.Variables(0).Value()
current_precipitation = current.Variables(1).Value()
current_apparent_temperature = current.Variables(2).Value()
current_weather_code = current.Variables(3).Value()
current_wind_speed = current.Variables(4).Value()

print(f"Current time: {current.Time()}")
print(f"Current temperature_2m: {current_temperature_2m}")
print(f"Current precipitation: {current_precipitation}")
print(f"Current apparent temperature: {current_apparent_temperature}")
print(f"Current wind speed: {current_wind_speed}")
