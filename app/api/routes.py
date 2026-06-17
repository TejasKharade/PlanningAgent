from fastapi import APIRouter

from app.schemas import BlogRequest
from app.service import generate_blog

router = APIRouter()


@router.post("/generate-blog")
def generate_blog_api(request: BlogRequest):

    blog = generate_blog(request.topic)

    return {
        "topic": request.topic,
        "blog": blog,
    }