# 第7回 解答

## 演習

<!-- アカウント ID・メールアドレス・トークン・パスワード・画面の URL は書かないでください。`aws sts get-caller-identity` の `Arn` にはメールアドレスが含まれるので貼りません。plan は、problem.md の STEP 3 の手順 5 のコマンド（`terraform show -no-color day7.tfplan | sed ...`）の結果から貼ります。終わらなかった STEP は、空欄のままでかまいません。 -->

- STEP 3 の plan の最後の行：`Plan: 36 to add, 0 to change, 0 to destroy.`
- STEP 3 の plan のうち、`aws_lambda_function.chat` のブロック（`# aws_lambda_function.chat will be created` の行から、対応する `}` まで）：

```text
  # aws_lambda_function.chat will be created
  + resource "aws_lambda_function" "chat" {
      + architectures                  = (known after apply)
      + arn                            = (known after apply)
      + code_sha256                    = (known after apply)
      + filename                       = "./.build/chat_lambda.zip"
      + function_name                  = "simplechat-chat"
      + handler                        = "index.lambda_handler"
      + id                             = (known after apply)
      + invoke_arn                     = (known after apply)
      + last_modified                  = (known after apply)
      + memory_size                    = 128
      + package_type                   = "Zip"
      + publish                        = false
      + qualified_arn                  = (known after apply)
      + qualified_invoke_arn           = (known after apply)
      + region                         = "us-east-1"
      + reserved_concurrent_executions = -1
      + response_streaming_invoke_arn  = (known after apply)
      + role                           = (known after apply)
      + runtime                        = "python3.14"
      + signing_job_arn                = (known after apply)
      + signing_profile_version_arn    = (known after apply)
      + skip_destroy                   = false
      + source_code_hash               = "brxEawySDbKyPxuBaYHMWxOTTst568fAsfmeVyulcu0="
      + source_code_size               = (known after apply)
      + tags_all                       = {
          + "Environment" = "Dev"
          + "ManagedBy"   = "Terraform"
          + "Project"     = "simplechat"
        }
      + timeout                        = 30
      + version                        = (known after apply)

      + environment {
          + variables = {
              + "MODEL_ID"                = "us.amazon.nova-lite-v1:0"
              + "SHARED_BEDROCK_ROLE_ARN" = "arn:aws:iam::<ACCOUNT_ID>:role/simplechat-shared-bedrock"
            }
        }

      + ephemeral_storage (known after apply)

      + logging_config (known after apply)

      + tracing_config (known after apply)
    }
```

- STEP 4 の apply の最後の行：`Apply complete! Resources: 36 added, 0 changed, 0 destroyed.`
- STEP 4 の `cloudfront_distribution_id`：`E1W1Q4EVI10E1K`
- STEP 5 のログイン前の API の結果（`curl` の 1 行目）：`HTTP/2 401`
- STEP 5 の Lambda のログ（STEP 5 の手順 7 のコマンドで表示された行）：

```text
2026-12-04T03:04:05.526000+00:00 2026/12/04/[$LATEST]fa7ced39d0c540f690b8b0a3d0b19180 Using model: us.amazon.nova-lite-v1:0
2026-12-04T03:04:06.601000+00:00 2026/12/04/[$LATEST]fa7ced39d0c540f690b8b0a3d0b19180 Bedrock response: {"output": {"message": {"content": [{"text": "桃太郎は、ある日、鬼が村を襲っているのを見たので、鬼退治に旅に出ました。途中で犬、猿、雉鳥と出会い、友人となり、協力して鬼退治に成功しました。桃太郎は村を救い、その後も冒険を続け、幸せに暮らしました。"}], "role": "assistant"}}, "stopReason": "end_turn", "usage": {"inputTokens": 11, "outputTokens": 79, "totalTokens": 90, "cacheReadInputTokenCount": 0, "cacheWriteInputTokenCount": 0}}
2026-12-04T03:04:06.607000+00:00 2026/12/04/[$LATEST]fa7ced39d0c540f690b8b0a3d0b19180 REPORT RequestId: c0028a4a-6b0b-40db-8c22-51e1ca99208b	Duration: 2887.34 ms	Billed Duration: 3241 ms	Memory Size: 128 MB	Max Memory Used: 90 MB	Init Duration: 353.65 ms
```

- 気づき・疑問：作成する 36 件のうち 18 件が API Gateway まわりで、そのうち 10 件はブラウザからの呼び出し（CORS）のための定義だった。質問を 3 回送ったが、3 回とも Lambda が起動し直され、実行時間は約 3 秒だった（2,887〜3,153 ms）。Codespaces ではなく Mac のローカルで行った（Terraform は `hashicorp/tap` から v1.17.3 を入れた）。

## 宿題

<!-- 基礎・実装・発展1・発展2の順に進め、できたところまで書いて提出します。 -->

- どこまで進んだか：発展1
- やったこと：基礎は、演習の STEP 1〜5 のあと、公開範囲と構成を Terraform の定義と照らして整理し、推論の月額を試算した。実装は、モデルを Nova Micro に変えて同じ質問で比べ、元に戻した。発展1 は、接続先を Gemini API に変えて動作を確かめ、元に戻した。
- 基礎の記録（動作・公開範囲・構成・月額試算。実装・発展1・発展2 は下の欄に書きます）：
  - **動作**：2026-12-04 12:04（日本時間）に「桃太郎の話を3行で教えて」と質問した。モデルは `us.amazon.nova-lite-v1:0`（自分のアカウントの Bedrock）、入力 11・出力 79 トークン、実行時間 2,887 ms（別に起動 354 ms）、メモリは 128 MB のうち 90 MB。
  - **公開範囲**：画面の URL は誰でも開けるが、出るのはログイン画面まで（S3 は非公開で、CloudFront からだけ読める）。API（`POST /chat`）は Cognito でログインした人だけが使え、未ログインは API Gateway が 401 を返して Lambda は呼ばれない。サインアップはできず、使えるのは `allowed_emails` の 1 人だけ（`allow_admin_create_user_only = true`）。ログインしないと、質問を送って回答を得ることができない。
  - **構成**（plan の 36 件を役割ごとに分けた）：画面の配信は CloudFront（2 件）、画面ファイルの保存は S3（8 件）、利用者の認証は Cognito（3 件）、API の入口は API Gateway（18 件。うち 10 件は CORS 用の定義）、アプリの処理は Lambda と実行ロール（3 件）、回答の生成は Bedrock を呼ぶ権限（1 件）、ログは CloudWatch Logs（1 件）。このほかに、Terraform の管理外の state 用 S3 バケットが 1 つある。
  - **月額試算**（推論だけ。無料利用枠を引く前）：20,000 回／月（100 人 × 10 回 × 20 日）×（入力 11 × $0.06 ＋ 出力 79 × $0.24）÷ 100 万 = **$0.39／月**。トークン数は上のログの実測、単価は Bedrock の料金ページ（地理的クロスリージョン推論およびリージョン内、Standard Tier、バージニア北部）で 2026-12-04 に確認した。出力が費用の 97% を占める。会話を続けると履歴が入力に加わるので、実際はこれより多くなる。Lambda・API Gateway などの費用は含めていない。
- AI ツールを使った箇所と、自分で確かめた範囲：AI（Claude のチャット）は、手順の案内とローカル向けの読み替え、保存した plan の読み合わせ、公開範囲と構成の整理、月額の計算、この文書の下書きに使った。発展1 のコードは、チャットで作った指示文を Claude Code に渡して書かせた（計画と実装の 2 か所で止めて報告させ、AWS への操作はさせていない）。自分で行って確かめたのは、コマンドの実行、実行先の確認、plan と apply、ログインと質問、未ログインの 401、ログ、Gemini API への `curl`、API キーの保存、元に戻す操作。
- 気づき・疑問：
  - 認証は API Gateway で止まるので、未ログインのアクセスでは Lambda も Bedrock も動かない。一方、画面の URL は誰でも開けるので、配信の転送量は認証では止められない（講義の Case Study ④ と同じ形）。
  - 月額は出力トークンでほぼ決まる。`maxTokens`（512）が費用の上限の目安になる（20,000 回なら最大 $2.46／月）。
  - Gemini API は、キーの誤りも本文の誤りも 400 で返し、役割名の誤りは 200 で通した。講義の切り分けの表は出発点で、実際には応答の本文まで読む必要があった。

### 実装 の記録

<!-- 実装まで進んだら書きます。 -->

- 変更したところと理由：`terraform.tfvars` の `model_id` を `us.amazon.nova-micro-v1:0` に変えた（1 行）。単価が安いモデルで、回答と費用がどう変わるかを見るため。
- plan の差分（最後の行と、変わるリソース）：`Plan: 0 to add, 1 to change, 0 to destroy.`。変わるのは `aws_lambda_function.chat`（update in-place）の環境変数 `MODEL_ID` だけ（`"us.amazon.nova-lite-v1:0" -> "us.amazon.nova-micro-v1:0"`）。
- 変更の前後の結果（同じ質問での違い）：質問は「桃太郎の話を3行で教えて」。どれも履歴なしで、Lambda が起動し直された直後の 1 回。

| | 変更前（Nova Lite） | 変更後（Nova Micro） | 戻した後（Nova Lite） |
|---|---|---|---|
| トークン数（入力／出力） | 11 / 79 | 11 / 82 | 11 / 64 |
| 実行時間 | 2,887 ms | 2,672 ms | 2,912 ms |
| 20,000 回／月の推論の費用 | $0.39 | $0.24 | $0.32 |

  ログの `Using model:` が Nova Micro に変わり、変更は公開版に反映された。単価は Nova Lite の約 58% なので、同じトークン数なら費用は約 42% 下がる。ただし、同じ Nova Lite でも出力が 79 と 64 トークンで内容も違い、1 回ずつの比較では、モデルの違いと実行ごとの揺れを区別できなかった。
- 戻し方と、戻した結果：`model_id` を手で元の値に書き直し（`terraform.tfvars` は Git に入っていないので、`git restore` では戻らない）、plan（`0 to add, 1 to change, 0 to destroy`）と apply をした。同じ質問で、ログの `Using model:` が `us.amazon.nova-lite-v1:0` に戻ったことを確かめた。

### 発展1 の記録

<!-- 発展1 まで進んだら書きます。API キーは書きません。 -->

- 接続先と、使ったモデル：Gemini API（`v1beta` の `generateContent`）、`gemini-3.5-flash-lite`（無料枠）。変更したコードの差分は [results/dev1_gemini.patch](results/dev1_gemini.patch) に残した。
- API の仕様（認証・リクエストとレスポンスの形）：

| 項目 | Bedrock（元のコード） | Gemini API（書き換えたコード） |
|---|---|---|
| 認証 | Lambda の実行ロール（IAM） | ヘッダー `x-goog-api-key` |
| 会話の履歴 | `messages`（役割は `user`・`assistant`） | `contents`（役割は `user`・`model`） |
| 発言の本文 | `"content": [{"text": ...}]` | `"parts": [{"text": ...}]` |
| 生成の設定 | `inferenceConfig`（`maxTokens` など） | `generationConfig`（`maxOutputTokens: 512` だけ） |
| 回答 | `output.message.content[0].text` | `candidates[0].content.parts` の `text` |
| トークン数 | `usage` | `usageMetadata` |

- API キーの渡し方：AWS CLI で Secrets Manager に保存した（Terraform を通さないので、キーは state に入らない）。`lambda.tf` では、シークレットを名前から探して ARN だけを読み、実行ロールにこのシークレットだけの `secretsmanager:GetSecretValue` を加え、ARN を環境変数で渡した。`index.py` は最初の呼び出しでキーを読み、使い回す。plan は `Plan: 1 to add, 1 to change, 0 to destroy.` で、キーの値は plan にもログにも出ていない。
- 観測した失敗と、その原因・修正の根拠：デプロイの前に、手元から `curl` で確かめた。デプロイ後の失敗（権限の反映待ち、429、タイムアウトなど）は起きなかった。

| 送ったもの | 結果 | 修正の根拠 |
|---|---|---|
| Bedrock 用の本文（`messages`・`inferenceConfig`） | `400` `INVALID_ARGUMENT`（`Unknown name "messages"` など） | 合っていない項目が名指しされるので、`contents`・`generationConfig` に書き換えた |
| 間違った API キー | `400` `INVALID_ARGUMENT`（`reason` は `API_KEY_INVALID`） | 認証の失敗も 400 で、本文の誤りと区別できない。ログに状態コードと応答の本文の両方を出すようにした |
| 役割を `assistant` のままにした会話 | `200` で回答が返った | エラーにならず気づけないので、公式の仕様（`user`・`model`）に合わせて変換した |

- 動作の結果（Lambda のログなど）：画面から、同じ会話で 2 つの質問を送った。2 つ目は入力が 54 トークンで、1 つ目の質問と回答が履歴として送られている。実行時間は 1 つ目が 3,336 ms（起動直後）、2 つ目が 854 ms（同じ実行環境の使い回し）。

```text
2026-12-04T05:57:42.008000+00:00 2026/12/04/[$LATEST]6a209a0947b542f6adfb79aaabd917d6 Using model: gemini-3.5-flash-lite
2026-12-04T05:57:43.499000+00:00 2026/12/04/[$LATEST]6a209a0947b542f6adfb79aaabd917d6 Gemini response: {"candidates": [{"content": {"parts": [{"text": "桃から生まれた桃太郎が、犬・猿・キジを仲間にして鬼ヶ島へ行き、見事に鬼を退治して宝を持ち帰りました。", "thoughtSignature": "（省略）"}], "role": "model"}, "finishReason": "STOP", "index": 0}], "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 34, "totalTokenCount": 43, "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 9}], "serviceTier": "standard"}, "modelVersion": "gemini-3.5-flash-lite", "responseId": "VlYSa-uaNNKuytMP46jy6Qg"}
2026-12-04T05:57:43.509000+00:00 2026/12/04/[$LATEST]6a209a0947b542f6adfb79aaabd917d6 REPORT RequestId: 65340fe8-3bd9-4a5e-a688-99fc4c7ca9a0	Duration: 3336.44 ms	Billed Duration: 3675 ms	Memory Size: 128 MB	Max Memory Used: 92 MB	Init Duration: 337.90 ms
2026-12-04T05:57:55.423000+00:00 2026/12/04/[$LATEST]6a209a0947b542f6adfb79aaabd917d6 Using model: gemini-3.5-flash-lite
2026-12-04T05:57:56.275000+00:00 2026/12/04/[$LATEST]6a209a0947b542f6adfb79aaabd917d6 Gemini response: {"candidates": [{"content": {"parts": [{"text": "仲間との協力が勝利を生む。", "thoughtSignature": "（省略）"}], "role": "model"}, "finishReason": "STOP", "index": 0}], "usageMetadata": {"promptTokenCount": 54, "candidatesTokenCount": 8, "totalTokenCount": 62, "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 54}], "serviceTier": "standard"}, "modelVersion": "gemini-3.5-flash-lite", "responseId": "Y1YSa4HIH8riytMPl8-70Qk"}
2026-12-04T05:57:56.277000+00:00 2026/12/04/[$LATEST]6a209a0947b542f6adfb79aaabd917d6 REPORT RequestId: f40f629f-95f5-41d0-8fd4-cd6ece590fb7	Duration: 853.88 ms	Billed Duration: 854 ms	Memory Size: 128 MB	Max Memory Used: 93 MB
```

- 元に戻した結果（発展2 に進む場合。plan の最後の行と、ログの `Using model:`）：`git restore` で 2 つのファイルを戻し、`model_id` を書き直した。plan は `Plan: 0 to add, 1 to change, 1 to destroy.`（発展1 で加えた権限の削除と、Lambda の更新）。適用後、ログの `Using model:` が `us.amazon.nova-lite-v1:0` になり、Bedrock の回答が返った。シークレットは、片付けのときに削除した。

### 発展2 の記録

<!-- 発展2 まで進んだら書きます。plan やログは、必要な部分を貼り付けてかまいません（アカウント ID・メールアドレスは伏せます。plan は STEP 3 の手順 5 のコマンドの結果から貼ります）。 -->

- 2-1 判断の基準（Green を出す前に決めたもの）：
- 2-1 Green の変更：
- 2-1 各段階の plan の最後の行（エイリアス化・カナリア・切り替え・切り戻し）：
- 2-1 カナリアの結果（バージョンごとの回数、ログで見た違い）：
- 2-1 切り替えたか、切り戻したか、その理由：
- 2-1 切り戻しにかかった時間：
- 2-1 Terraform を通さずに切り戻したときの plan と、どちらにそろえたか：
- 2-2 使った AI と、指示（貼り付け）：
- 2-2 ① デプロイの報告と、自分の判断：
- 2-2 ② カナリアの状況の報告と、自分の判断：
- 2-2 ③ 切り替えの報告と、自分の判断：
- 2-2 AI の誤り・ルールに反した動き、自分で行った 2-1 との違い：

## 片付け

<!-- 宿題まで書き終え、もう AWS を使わないと決めたときに片付けて、この欄を書いて push します。
     期限を過ぎても発展を続ける場合は「後で行う」を選んで予定の時期を書き、片付けたらこの欄を書き直して push します。 -->

- 片付けの状況：済（2026-12-04。発展1 で保存した Secrets Manager のシークレットも削除し、AWS CLI で Lambda・CloudFront・API Gateway・Cognito・CloudWatch Logs・Secrets Manager・S3 に何も残っていないことを確かめた）
- `terraform destroy` の最後の行：`Destroy complete! Resources: 36 destroyed.`
- state 用のバケットの削除（`delete-state-bucket.sh` の最後の行。バケット名に含まれるアカウント ID は伏せます）：`バケット simplechat-tfstate-<ACCOUNT_ID>-us-east-1 を削除しました。`（Mac の標準の bash 3.2 では、スクリプトの中の `--query` の波かっこがブレース展開されて、何も削除しないまま止まった。`bash +B ./simplechat/scripts/delete-state-bucket.sh` で実行し直して通った）
