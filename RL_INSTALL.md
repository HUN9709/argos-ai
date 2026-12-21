# 4.6-M · Windows 학습 환경 설치와 점검

상위 ARGOS 저장소 루트에서 PowerShell을 연다. 학습 런타임은 `local\rl-env\Scripts\python.exe`를 사용한다. 모델은 `local\rl-models`에 따로 둔다. 설치 도구는 증권사 계정이나 API 키를 사용하지 않는다.

## 기존 환경 확인

아래 명령은 인터넷 연결 없이 검사만 실행한다. 설치된 Python의 버전, 필수 패키지 버전, `pip check`, 선택한 장치에서의 텐서 계산, 지정한 모델과 토크나이저 파일의 SHA-256을 확인한다.

```powershell
.\local\rl-env\Scripts\python.exe -I -B -X utf8 .\tools\setup_rl.py --device cuda --model both --check
```

모든 항목을 통과하면 마지막 줄에 `PASS  ARGOS RL cuda both`가 표시된다. `--device`는 **설치한 PyTorch 빌드**와 일치해야 한다. CUDA 빌드에서도 ARGOS 실험 설정으로 CPU 학습을 선택할 수 있다. CPU 전용 빌드는 GPU를 사용할 수 없다.

## 새 환경 준비

1. Windows x64에 일반 CPython 3.13을 준비한다. ARM64나 자유 스레딩 빌드는 대상에서 제외한다. 현재 검증한 버전은 3.13.9다. 프로젝트의 `modules\argos-ai`와 `tools` 폴더가 있어야 한다.
2. 실행 중인 학습을 종료한다. 아래 예시의 `$Python`을 해당 컴퓨터의 Python 실행 파일 경로로 맞춘다. 이 PC의 검증 경로를 예시로 사용했다.
3. 장치와 모델을 선택하고 한 번만 실행한다. 최초 설치는 네트워크가 필요하다.

```powershell
$Python = 'C:\ProgramData\anaconda3\python.exe'
& $Python -I -B -X utf8 .\tools\setup_rl.py --device cuda --model both
```

| 인자 | 선택과 동작 |
|---|---|
| `--device cuda` | [PyTorch CUDA 12.8](https://download.pytorch.org/whl/cu128/torch/)의 `torch==2.11.0+cu128`을 받는다. 호환되는 NVIDIA 장치와 드라이버가 필요하다. |
| `--device cpu` | [PyTorch CPU](https://download.pytorch.org/whl/cpu/torch/)의 `torch==2.11.0+cpu`를 받는다. |
| `--model none` | 기본값이다. Kronos 파일은 설치하거나 검사하지 않는다. 기존 파일도 보존한다. |
| `--model small`, `base`, `both` | `tools\setup_kronos.py`로 선택한 가중치와 공통 토크나이저를 준비한다. 두 모델 합계는 약 524MB다. [모델 버전과 검증 방법](KRONOS.md)을 참고한다. |
| `--check` | 설치와 다운로드를 생략한다. 실패하면 종료 코드가 0이 아닌 값으로 반환된다. |

`tools\setup_rl.py`가 Windows용 가상환경을 만들고 PyPI로부터 누락된 패키지를 고정 버전으로 설치한다. 작업 프로세스에 필요한 NumPy 2.3.5, safetensors 0.6.2, psutil 7.1.3과 PyTorch 의존성인 setuptools 80.9.0, filelock, typing-extensions, SymPy, mpmath, NetworkX, Jinja2, MarkupSafe, fsspec이 포함된다. PyTorch는 선택한 공식 저장소에서 `--no-deps`로 별도 설치한다. 설치 후 버전과 의존성을 다시 검사한다.

## 실패 시 확인 사항

- **버전 충돌**이 발생하면 설치를 멈춘다. 도구가 기존 패키지를 교체하거나 다른 장치로 전환하지 않는다. 빌드 변경이 꼭 필요할 때는 앱을 닫고 기존 환경을 별도 이름으로 보존한 다음 새 환경을 준비한다. 이전 환경을 다시 쓰려면 원래 경로를 복원한다.
- **다운로드가 중단**되면 같은 설치 명령을 다시 실행한다. 유효한 가상환경에는 빠진 패키지만 추가한다. 가상환경 자체가 손상된 경우 자동으로 초기화하지 않는다.
- **CUDA 검사 실패** 시 NVIDIA 드라이버와 장치를 점검한다. 오류 상태에서 자동으로 CPU 학습을 시작하지 않는다.
- **모델 파일 오류**는 [Kronos 설치 문서](KRONOS.md)에 따라 해당 파일을 보존한 뒤 복구한다. 설치가 끝나면 학습 화면을 다시 열어 준비 상태를 갱신한다.

이 PC에서는 기존 CUDA 환경에서 도움말, 두 모델을 포함한 오프라인 검사, CPU 빌드 불일치 시 중단 동작을 확인했다. 새 가상환경 설치와 CPU 전용 빌드 설치는 이번 점검에서 실행하지 않았다.
