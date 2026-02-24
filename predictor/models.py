from django.contrib.auth.models import User
from django.db import models


class PredictionRequest(models.Model):
    """
    Database table to store entropy prediction requests.
    Each row = one file upload + prediction result.
    """
    
    STATUS_CHOICES = [
        ('pending', 'Pending'),
        ('completed', 'Completed'),
        ('error', 'Error'),
    ]
    
    # === User & File Info ===
    user = models.ForeignKey(User, on_delete=models.CASCADE)
    uploaded_file = models.FileField(upload_to='bitstrings/')
    subsystem_mask = models.CharField(
        max_length=100, 
        blank=True,
        help_text="Optional: e.g., '111000' (1=Subsystem A)"
    )
    submitted_at = models.DateTimeField(auto_now_add=True)
    
    # === Prediction Results ===
    result = models.FloatField(
        null=True, 
        blank=True,
        help_text="Predicted von Neumann entropy"
    )
    system_size = models.IntegerField(
        null=True, 
        blank=True,
        help_text="Total number of sites (N)"
    )
    
    # === Status Tracking ===
    status = models.CharField(
        max_length=10, 
        choices=STATUS_CHOICES, 
        default='pending'
    )
    notes = models.TextField(
        blank=True,
        help_text="Error messages or additional info"
    )
    
    def __str__(self):
        return f"{self.user.username} - {self.status} - {self.submitted_at.strftime('%Y-%m-%d')}"
    
    class Meta:
        ordering = ['-submitted_at']  # Newest first
