# SEON Open API 연동 가이드 v1.3

고객사 MES/ERP 시스템이 SEON Monitor의 설비 데이터를 조회하기 위한 REST API 안내서입니다.

## 인증
모든 요청 헤더에 `Authorization: Bearer <API_KEY>`를 넣어야 합니다. API 키는 SEON Monitor 관리자 화면 > 설정 > API 키 메뉴에서 발급합니다. 키 유효기간은 1년입니다.

## 호출 한도 (Rate Limit)
- 기본 요금제: 고객사당 분당 600회
- 엔터프라이즈 요금제: 고객사당 분당 3,000회
- 한도를 넘으면 HTTP 429와 함께 `Retry-After` 헤더가 반환됩니다.

## 주요 엔드포인트
| Method | Path | 설명 |
|---|---|---|
| GET | /v1/devices | 게이트웨이 목록 조회 |
| GET | /v1/devices/{id}/metrics?from=&to= | 설비 측정값 조회 (최대 7일 구간) |
| GET | /v1/alerts?status=open | 미해결 알람 조회 |
| POST | /v1/webhooks | 알람 웹훅 등록 |

## 오류 코드
| 코드 | 의미 | 조치 |
|---|---|---|
| E1001 | 인증 실패 | API 키 확인 |
| E1003 | 조회 구간 초과 | from~to를 7일 이내로 조정 |
| E2010 | 디바이스 오프라인 | 게이트웨이 전원 및 통신 상태 확인 |
| E5000 | 서버 내부 오류 | 기술지원(support@seontech.co.kr) 문의 |
