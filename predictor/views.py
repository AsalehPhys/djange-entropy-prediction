from django.contrib.auth.mixins import LoginRequiredMixin
from django.urls import reverse_lazy
from django.views.generic.edit import CreateView
from django.views.generic.list import ListView

from .forms import PredictionForm
from .ml_service import predict_entropy_from_csv
from .models import PredictionRequest


class PredictionCreate(LoginRequiredMixin, CreateView):
    model = PredictionRequest
    form_class = PredictionForm
    template_name = 'predictor/upload.html'
    success_url = reverse_lazy('dashboard')
    
    def form_valid(self, form):
        # 🔑 KEY FIX: Set the user BEFORE saving
        form.instance.user = self.request.user
        
        # Now save the form (file is uploaded, user is set)
        response = super().form_valid(form)
        
        # Run prediction
        result = predict_entropy_from_csv(
            self.object.uploaded_file.path,
            subsystem_mask=self.object.subsystem_mask or None
        )
        
        # Update with results
        if result["success"]:
            self.object.result = result["entropy"]
            self.object.system_size = result["system_size"]
            self.object.status = 'completed'
            self.object.notes = f"{self.object.notes or ''}\n✓ Device: {result['device']}"
        else:
            self.object.status = 'error'
            self.object.notes = f"{self.object.notes or ''}\n✗ Error: {result['error']}"
        
        self.object.save()
        return response

class DashboardView(LoginRequiredMixin, ListView):
    model = PredictionRequest
    template_name = 'predictor/dashboard.html'
    context_object_name = 'predictions'
    
    def get_queryset(self):
        return PredictionRequest.objects.filter(
            user=self.request.user
        ).order_by('-submitted_at')[:10]