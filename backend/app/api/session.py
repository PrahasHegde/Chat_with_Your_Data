from fastapi import APIRouter, Request, Response

from app.auth import COOKIE, SESSION_SECONDS, Auth
from app.schemas import SessionOut, SignIn

router = APIRouter(prefix="/session", tags=["session"])


@router.get("", response_model=SessionOut)
def get_session(request: Request):
    auth: Auth = request.app.state.auth
    return SessionOut(required=auth.required, signed_in=auth.accepts(request.cookies.get(COOKIE)))


@router.post("", response_model=SessionOut)
def sign_in(body: SignIn, request: Request, response: Response):
    auth: Auth = request.app.state.auth
    if auth.required:
        client = request.client.host if request.client else ""
        response.set_cookie(
            COOKIE,
            auth.sign_in(body.password, client),
            max_age=SESSION_SECONDS,
            httponly=True,
            samesite="strict",
            secure=request.url.scheme == "https",
        )
    return SessionOut(required=auth.required, signed_in=True)


@router.delete("", status_code=204)
def sign_out(response: Response):
    response.delete_cookie(COOKIE, httponly=True, samesite="strict")
