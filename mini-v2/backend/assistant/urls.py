from django.urls import path
from .views import generate_code_view

urlpatterns = [
    path("generate_code/", generate_code_view, name="generate_code"),
]