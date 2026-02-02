import supervision as sv
import inspect

print(f"Supervision version: {sv.__version__}")
print(inspect.signature(sv.PolygonZone.__init__))
