from django.shortcuts import redirect
from django.urls import path

from .views import DashboardView, PredictionCreate


def redirect_to_login(request):
    return redirect('login')

urlpatterns = [
    path('upload/', PredictionCreate.as_view(), name='upload'),
    
    path('dashboard/', DashboardView.as_view(), name='dashboard'),
]