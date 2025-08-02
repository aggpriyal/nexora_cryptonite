# Worker Timeout Fix - Deployment Guide

## Problem
The application was experiencing worker timeout issues during deployment due to heavy machine learning models being loaded at the module level during Django startup.

## Root Cause
The following heavy models were being loaded when the Django application started:
1. `SentenceTransformer('all-MiniLM-L6-v2')` in `ai_utils.py`
2. `T5ForConditionalGeneration.from_pretrained("ramsrigouthamg/t5_paraphraser")` in `ai_utils.py`
3. `T5Tokenizer.from_pretrained("ramsrigouthamg/t5_paraphraser")` in `ai_utils.py`
4. `SentenceTransformer('all-MiniLM-L6-v2')` in `train_model.py`

These models take significant time to load and were causing the worker timeout error: `[CRITICAL] WORKER TIMEOUT (pid:105)`.

## Solutions Implemented

### 1. Lazy Loading for ML Models
- Modified `ai_utils.py` to use lazy loading for heavy models
- Models are now only loaded when actually needed, not during application startup
- Added helper functions: `get_sbert_model()`, `get_paraphrase_model()`, `get_paraphrase_tokenizer()`

### 2. Gunicorn Configuration
- Created `gunicorn.conf.py` with optimized settings:
  - Increased timeout to 120 seconds
  - Reduced workers to 2 to prevent memory issues
  - Used sync workers for better stability
  - Added proper logging and error handling

### 3. Django Settings Optimization
- Added Gunicorn configuration settings in `settings.py`
- Added comprehensive logging configuration
- Optimized for production deployment

### 4. Deployment Scripts
- Created `start.sh` startup script
- Created `Procfile` for platforms like Render
- Added proper environment variable handling

## Files Modified

1. **`main/ai_utils.py`**
   - Removed module-level model loading
   - Added lazy loading functions
   - Updated all model usage to use lazy loading

2. **`main/train_model.py`**
   - Removed module-level SentenceTransformer import
   - Added lazy loading function

3. **`app/settings.py`**
   - Added Gunicorn configuration settings
   - Added comprehensive logging configuration

4. **`gunicorn.conf.py`** (new file)
   - Optimized Gunicorn configuration
   - Increased timeout values
   - Reduced worker count

5. **`start.sh`** (new file)
   - Startup script with proper initialization
   - Database migrations and static file collection

6. **`Procfile`** (new file)
   - For platforms that use Procfile

## Deployment Instructions

### For Render.com
1. The application should now deploy without worker timeout issues
2. The `Procfile` will be automatically used
3. Environment variables should be set in Render dashboard

### For Other Platforms
1. Use the `start.sh` script as your startup command
2. Or use the Gunicorn command directly:
   ```bash
   gunicorn --config gunicorn.conf.py --timeout 120 --workers 2 --worker-class sync --max-requests 1000 --max-requests-jitter 100 --preload app.wsgi:application
   ```

### Environment Variables Required
Make sure these are set in your deployment platform:
- `SECRET_KEY`
- `DEBUG=False` (for production)
- `DATABASE_URL` (for PostgreSQL)
- `GROQ_API_KEY` (for AI features)

## Performance Improvements

1. **Faster Startup**: Models are only loaded when needed
2. **Better Memory Usage**: Reduced worker count and optimized settings
3. **Improved Stability**: Sync workers and proper timeout handling
4. **Better Logging**: Comprehensive logging for debugging

## Monitoring

The application now includes:
- Detailed logging configuration
- Worker lifecycle monitoring
- Error tracking and reporting
- Performance metrics

## Testing

After deployment, test these features to ensure they work:
1. AI chatbot functionality
2. Project recommendation system
3. Pitch analysis features
4. File upload and media serving

## Troubleshooting

If you still experience issues:

1. **Check Logs**: Look for detailed error messages in the application logs
2. **Monitor Memory**: Ensure your deployment platform has sufficient memory
3. **Database Connection**: Verify database connectivity
4. **Environment Variables**: Ensure all required variables are set

## Future Optimizations

1. Consider using model caching for frequently used models
2. Implement model versioning for better updates
3. Add health check endpoints
4. Consider using async workers for better performance (if memory allows) 