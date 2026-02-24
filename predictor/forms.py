from django import forms

from .models import PredictionRequest


class PredictionForm(forms.ModelForm):
    class Meta:
        model = PredictionRequest
        fields = ['uploaded_file', 'subsystem_mask', 'notes']
        widgets = {
            'subsystem_mask': forms.TextInput(attrs={
                'class': 'form-control',
                'placeholder': "Optional: e.g., '111000' (1=Subsystem A)"
            }),
            'notes': forms.Textarea(attrs={
                'class': 'form-control',
                'rows': 2,
                'placeholder': 'Optional: system parameters, comments...'
            }),
            'uploaded_file': forms.ClearableFileInput(attrs={
                'class': 'form-control'
            })
        }
    
    def clean_uploaded_file(self):
        file = self.cleaned_data.get('uploaded_file')
        if file:
            # Check file extension
            if not file.name.endswith(('.csv', '.json')):
                raise forms.ValidationError("Please upload a CSV or JSON file.")
            # Check file size (max 10MB)
            if file.size > 10 * 1024 * 1024:
                raise forms.ValidationError("File too large (>10MB).")
        return file