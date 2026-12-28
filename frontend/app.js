const $ = (id) => document.getElementById(id);
const translations = {
  en: {
    workspace:"WORKSPACE",dashboard:"Dashboard",authTab:"Authentication",authEyebrow:"AUTHENTICATION",model:"Model & session",connection:"Connection",historyTab:"History",notificationsTab:"Notifications",notificationsTitle:"Notifications.",notificationsSubtitle:"Persistent history of alerts, errors, and session updates.",noNotifications:"No notifications yet.",markAllRead:"Mark all read",clearNotifications:"Clear",historyTitle:"Session history.",historySubtitle:"Re-run past model configurations or safely terminate and delete records.",noHistory:"No past sessions yet.",runAgain:"Run again",terminateDelete:"Terminate & delete",terminateConfirm:"Stop any running Colab runtime for this session and delete the history record?",rerunStarted:"Re-running session configuration",historyDeleted:"History record deleted",refresh:"Refresh",settings:"Settings",localOnly:"Local access only",privateTunnel:"Private SSH · No public tunnel",disconnected:"Disconnected",overview:"OVERVIEW",dashTitle:"Your inference workspace.",dashSubtitle:"A private OpenAI-compatible endpoint, powered by a Colab GPU.",newSession:"New session",idleTitle:"Session is idle",idleText:"There have been no recent requests. LocalColab will never stop your Colab session automatically.",sessionStatus:"SESSION STATUS",gpuMemory:"GPU MEMORY",generationSpeed:"GENERATION SPEED",requests:"REQUESTS",tokensProcessed:"tokens processed",avgSpeed:"Recent average",activeSession:"ACTIVE SESSION",runtimeLogs:"Runtime logs",liveActivity:"LIVE ACTIVITY",copyLogs:"Copy logs",logsCopied:"Logs copied to clipboard",logsCopyFailed:"Could not copy logs.",noLogsToCopy:"No logs to copy.",clear:"Clear",noLogs:"Events and runtime messages will appear here.",quickRestart:"Quick restart",stopSession:"Stop session",gpu:"GPU",modelFile:"MODEL FILE",contextLabel:"CONTEXT",started:"STARTED",configure:"CONFIGURE",modelTitle:"Start a Colab session.",modelSubtitle:"Choose a public GGUF model from Hugging Face. The model downloads to Colab, not your device.",chooseModel:"Choose a model",chooseModelHelp:"Search Hugging Face or enter a repository ID.",searchHf:"SEARCH HUGGING FACE",search:"Search",selectedModel:"SELECTED MODEL",changeModel:"Change model",retry:"Retry",loadingFiles:"Loading GGUF files…",orEnterRepo:"OR ENTER REPOSITORY",repoId:"HUGGING FACE REPOSITORY ID",ggufFile:"GGUF FILE",loadFiles:"Load files ↗",selectRepoFirst:"Enter a repository and load its files",publicOnly:"Only public repositories are supported in v1. Choose one GGUF file.",startRuntime:"Start the runtime",runtimeHelp:"LocalColab automatically selects a GPU, quantization-aware setup and context.",autoGpu:"Automatic GPU selection",autoGpuHelp:"Tries supported Colab GPU options with fallbacks",autoParallel:"Automatic concurrency",autoParallelHelp:"Targets 4 requests; reduces to 2 or 1 before context",gpuOption:"GPU",gpuOptionHelp:"AUTO tries A100 → L4 → T4. Picking a single GPU tries it first and steps down on capacity failure only (A100 → L4 → T4, L4 → T4, T4 has no lower tier). One request per tier, no retries, never silent.",contextOption:"Context",contextOptionHelp:"Token window per session; larger values need more VRAM",parallelOption:"Parallel requests",parallelOptionHelp:"Concurrent requests (not context); AUTO scales to fit",notRecommended:"500k (not recommended)",startSession:"Start session",computeNotice:"Starting a session allocates Google Colab compute. It is never started during setup or testing.",sessionProgress:"SESSION PROGRESS",startupTimeline:"Startup timeline",waitingStart:"Waiting to start…",gpuProvision:"Provision GPU",buildRuntime:"Build / restore llama.cpp",downloadModel:"Download model to Colab",openTunnel:"Open private SSH tunnel",longOps:"GPU allocation, builds and downloads can take time. Progress and logs stay visible here.",connect:"CONNECT",connectionTitle:"Your local API endpoint.",connectionSubtitle:"Use these credentials in any OpenAI-compatible app running on this device.",endpoint:"ENDPOINT",apiCredentials:"API credentials",baseUrl:"BASE URL",modelId:"MODEL ID",apiKey:"API KEY",copy:"Copy",copied:"Copied",revealKey:"Show key",hideKey:"Hide key",rotateKey:"Rotate API key",tunnelStatus:"TUNNEL STATUS",authStatus:"COLAB AUTH",quickSetup:"QUICK SETUP",useWithTools:"Use with your tools",envHelp:"Add the Base URL and API key to your OpenAI-compatible client.",keepPrivate:"Keep this key private.",keepPrivateText:"It protects your local API. Do not share the URL or key with anyone.",preferences:"PREFERENCES",settingsTitle:"Settings & authentication.",settingsSubtitle:"Manage Colab access, local cache and interface preferences.",colabAuthentication:"Google Colab authentication",authHelp:"Use the official Colab CLI authorization flow. LocalColab never asks for your Google password or cookies.",storageErrorTitle:"Token storage error",signInColab:"Sign in with Google",withGoogleNotApp:"with google not with app",signOut:"Sign out",signOutConfirmActive:"A Colab session is currently running. Stop it before signing out so no runtime is orphaned?",signOutForceConfirm:"Could not confirm that your Colab session has stopped. A GPU runtime may still be running in Colab. Sign out anyway?",signedOutToast:"Signed out of Google Colab",authCodeLabel:"AUTHORIZATION CODE FROM GOOGLE",verifyCode:"Verify",authHint:"A browser-based code flow will appear here. Never paste your password, cookies, or session data.",buildCache:"llama.cpp build cache",cacheHelp:"Pinned builds download directly inside Colab by default. Your local Docker cache is used only as a fallback if the in-Colab download fails.",cacheLocation:"LOCAL CACHE",llamaBuildsTitle:"llama.cpp build",llamaBuildsHelp:"Optional: pre-download verified pinned builds (b13514) for Colab T4, L4, and A100 GPUs as an offline fallback.",buildDownloaded:"Downloaded",buildNotDownloaded:"Not downloaded",downloadBuild:"Download",redownloadBuild:"Re-download",downloadingBuild:"Downloading…",driveUpload:"Optional Google Drive copy",driveHelp:"After building, optionally copy the build archive to your Google Drive. This step can be skipped.",appearance:"Appearance",appearanceHelp:"Choose your preferred language and color theme.",language:"Language",theme:"Theme",aboutText:"Independent project. Not affiliated with or endorsed by Google. Personal, interactive use only; not for selling or sharing access.",footerNote:"Independent project · Personal use only",signedOut:"Signed out",authenticated:"Authenticated",notCached:"Not cached",cached:"Cached",ready:"Ready",error:"Error",running:"Running",stale:"Connection lost",provisioning:"Provisioning",working:"Working",connecting:"Connecting",reconnecting:"Reconnecting",stop:"Stop",searching:"Searching…",loading:"Loading…",copyDone:"Copied to clipboard",keyRotated:"API key rotated",saved:"Settings saved",modelSelectError:"Choose a repository and GGUF file first.",repoRequired:"Enter a valid Hugging Face repository ID.",filesLoaded:"GGUF files loaded",noGguf:"No GGUF files found in this public repository.",authStarted:"Official Colab sign-in started",enterAuthCode:"Enter the authorization code shown by Google.",codeSent:"Authorization code submitted",starting:"Session startup started",stopConfirm:"Stop the current Colab session? This releases the GPU runtime.",sessionStopped:"Session stopped",stopFailed:"Could not confirm session stop. Check runtime logs.",restartConfirm:"Restart the same model in a fresh Colab runtime?",keyConfirm:"Rotate the local API key? Existing clients will need the new key.",publicOnlyError:"Only public Hugging Face repositories are supported in v1.",usagePreset:"USAGE PRESET",presetCustomized:"Customized",presetAgent:"Agent / coding",presetAgentDesc:"Dynamic context · up to 2 slots, largest context per request · prompt cache on",presetChat:"Chat",presetChatDesc:"4 parallel slots · balanced context · prompt cache on",promptCachingOption:"Prompt caching",promptCachingHelp:"Reuse KV cache for shared prefixes; speeds up multi-turn and agent loops",recommendedModels:"RECOMMENDED FOR YOUR GPU",recAutoNote:"AUTO tries A100 → L4 → T4; showing T4-safe baseline until allocated",recVerified:"Sizes verified",recCtxLabel:"ctx",recHeadroomLabel:"headroom",recSlotsLabel:"slots",recSlotLabel:"slot",elapsedTime:"ELAPSED",estComputeUnits:"EST. COMPUTE UNITS",costEstimateNote:"Rough est. range · Colab does not report exact units",roughEstSuffix:"rough est.",lastPromptLabel:"Last",promptShortLabel:"prompt",cachedShortLabel:"cached",idleAutoStopTitle:"Idle auto-stop",idleAutoStopHelp:"On by default (30 min). Automatically stops the Colab session after N minutes idle with a visible countdown first; you can change or disable it.",idleAutoStopToggle:"Auto-stop when idle",idleAutoStopToggleHelp:"Uses the existing clean stop path and cancels on any new request",idleAutoStopMinutes:"Idle timeout",idleAutoStopBannerTitle:"Session idle — auto-stop countdown",idleAutoStopBannerText:"No recent requests. Auto-stopping when countdown ends — any new request cancels it.",presetSelected:"Selected",stateOn:"On",stateOff:"Off",useThisModel:"Use this model",modelSelected:"Selected",recLoading:"Loading recommended models…",recEmpty:"No curated models fit this GPU tier. Search Hugging Face or enter a repository below.",recError:"Could not load recommended models.",themeLight:"Light",themeDark:"Dark",langSwitchLabel:"العربية",
    brandTagline:"Run AI locally on Colab GPU",navModel:"Model",navSession:"Session",navPlayground:"Playground",gpuRuntime:"GPU RUNTIME",docsSupport:"Docs & Support",alertsLabel:"Alerts",modelEyebrow:"MODEL",speedEyebrow:"SPEED",sessionProgressTitle:"Session progress",stepAuth:"Authenticate",stepProvision:"Allocate GPU",stepBuild:"Download build",stepModel:"Download model",stepTunnel:"Start server & tunnel",viewSessionDetails:"View session details",runtimeLabel:"Runtime",liveMetrics:"Live metrics",tokensGenerated:"Tokens generated",requestsTitle:"Requests",thisSession:"This session",metricsFooterNote:"Rough estimate while a session is active",viewHistory:"View history",logsTitle:"Logs",filterLogs:"Filter logs…",autoScroll:"Auto-scroll",sessionStatusTitle:"Current session",playgroundSoonTitle:"Playground is not available yet",playgroundSoonText:"Chat with your local model directly from LocalColab. This view will be enabled in a later update.",composerPlaceholder:"Message the model…",composerDisabledReason:"Chat is not available yet.",sendLabel:"Send",noRuntime:"No runtime",noActiveSession:"No active session",connectedLabel:"Connected",idleLabel:"Idle",startingLabel:"Starting",notSignedIn:"Not signed in",signedInToColab:"Signed in to Colab",officialColabCli:"Official Colab CLI",noGpu:"No GPU",waitingSession:"Waiting for a session",noModelRunning:"No model running",selectModelHint:"Select a GGUF model to start",loadedAndActive:"Loaded & active",downloadingLabel:"Downloading…",dynamicContextSizing:"Dynamic context sizing",nativeContextLimit:"model native context limit",noActiveColabSession:"No active Colab session",signInRequired:"Sign-in required",signedInColabSub:"Signed in to Google Colab",awaitingCodeSub:"Enter authorization code",waitingStartShort:"Waiting to start",llamaRuntimeSub:"llama.cpp runtime",serverTunnelSub:"llama-server · private SSH tunnel",endpointHealthy:"Endpoint healthy",activeBadge:"Active",waitingBadge:"Waiting",streamingLive:"Streaming live",linesWord:"lines",lineWord:"line",dashRunningSub:"Run AI models locally on your Colab GPU.",sessionSubtitle:"Monitor the active runtime, startup stages, and controls.",playgroundSubtitle:"Chat with your local model directly inside LocalColab.",authSubtitle:"Authorize Google Colab access using the official CLI flow.",slotsWord:"slots",slotWord:"slot",tokensPerSlot:"tokens / slot",liveLabel:"Live",sessionPrefix:"Session",startedLabel:"Started",agoLabel:"ago",
    hfRepoLabel:"Hugging Face repository",searchRepoPlaceholder:"Search Hugging Face or enter owner/model-name…",ggufFileLabel:"GGUF file",recommendedBadge:"Recommended",viewAllModels:"View all models",usagePresetTitle:"Usage preset",usagePresetSub:"How LocalColab shares context across requests.",runtimeOptionsTitle:"Runtime options",chipAgentSlots:"Up to 2 slots",autoCtxChip:"AUTO context",chipChatSlots:"4 slots",balancedChip:"Balanced",allModelsTitle:"All models",allModelsSubtitle:"Choose a verified model to download and load in your Colab session.",backToRecommended:"Back to recommended",searchModelsPlaceholder:"Search models…",sortLabel:"Sort:",sortRecommended:"Recommended",sortSizeAsc:"Size: smallest",sortSizeDesc:"Size: largest",sortContextDesc:"Context: highest",sortNameAsc:"Name: A–Z",filterAll:"All",filterFits:"Fits",filterCoding:"Coding",filterChat:"Chat",filterVision:"Vision",visionBadge:"Vision",filterSmall:"Small",modelsWord:"models",modelWord:"model",colModel:"MODEL",colSize:"SIZE",colContext:"CONTEXT",colGpuFit:"GPU FIT",fitsYourGpu:"Fits your GPU",tooLargeFor:"Too large for",catalogFooterNote:"Verified GGUF sizes from Hugging Face · downloaded directly inside your Colab session.",noMatchingModels:"No models match your current filter.",resetFilters:"Reset filters",ofVram:"of VRAM",contextWord:"context",ggufBestFitHint:"Balanced quality and speed — recommended default for your GPU.",ggufCustomHint:"Custom GGUF file selected. Check VRAM fit before starting.",
    restartLabel:"Restart",startupProgressTitle:"Startup progress",runtimeCardTitle:"Runtime",stepDownloadBuildColab:"Download llama.cpp build inside Colab",stepStartServer:"Start llama-server",stepOpenTunnel:"Open private tunnel",readyAccepting:"Model is accepting requests",modelServerReady:"Model server is ready",startingSessionTitle:"Starting Colab session…",reconnectingSessionTitle:"Reconnecting tunnel…",sessionErrorTitle:"Session error",idleAutoStopPrompt:"Stop the session automatically if idle for:",minutesWord:"minutes",openaiApiTitle:"OpenAI-compatible API",openaiApiSub:"Use this endpoint in any client that supports the OpenAI API format.",localServerRunning:"● Local server running",localOnlyIdle:"Local only",keepPrivateInline:"Keep this key private — it only works on this machine.",connectToolsTitle:"Connect your tools",connectToolsSub:"Pick a tool to see its ready-to-paste configuration.",pasteIntoTool:"Paste this into your tool settings.",lastLatencyLabel:"Last prefill",requestsSessionLabel:"Requests this session",cacheHitRateLabel:"Cache hit rate",tunnelConnectedTitle:"Private SSH tunnel connected",tunnelReconnectingTitle:"Reconnecting private SSH tunnel",tunnelDisconnectedTitle:"Private SSH tunnel disconnected",kiloSub:"VS Code agent · API settings",continueSub:"VS Code · config.yaml",openWebUiSub:"Web UI · Admin settings",privateSshSub:"Private SSH · Local only",sessionIdLabel:"SESSION ID",
    newChat:"New chat",pgPrivacyNote:"In-memory only · never saved or logged",pgStateReady:"Ready",pgStateNoSession:"No session",pgStateStarting:"Starting",pgStateReconnecting:"Reconnecting",pgStateStopped:"Stopped",pgEmptyReadyTitle:"Start a conversation",pgEmptyReadySub:"Responses stream directly from your active Colab GPU session. History lives in this tab only.",pgEmptyNoSessionTitle:"No model session running",pgEmptyNoSessionSub:"Start a Colab GPU session first to chat with your local model in Playground.",pgEmptyStartingTitle:"Starting model session…",pgEmptyReconnectingTitle:"Tunnel is reconnecting…",pgEmptyReconnectingSub:"The private SSH tunnel to Colab dropped briefly. Chat unlocks again automatically once connected.",pgEmptyStoppedTitle:"Session stopped",pgEmptyStoppedSub:"The model session stopped or hit an error. Review the session details or start a new session to keep chatting.",pgReasonReady:"Enter to send · Shift + Enter for new line",pgReasonStreaming:"Streaming response… click Stop to cancel.",pgReasonNoSession:"No active session — start a session to enable chat.",pgReasonStarting:"Session is starting — chat unlocks when ready.",pgReasonReconnecting:"Tunnel is reconnecting — please wait…",pgReasonStopped:"Session stopped or unavailable — restart or start a new session.",chooseModelBtn:"Choose a model",viewSessionBtn:"View session",stopGeneration:"Stop",noModelShort:"No model",youBadge:"YOU",generatingLive:"Generating…",stoppedBadge:"Stopped",errorBadge:"Error",tokensWord:"tokens",pgStarterCsv:"Write a Python function to read a CSV file",pgStarterCache:"Explain KV prompt caching in simple terms",pgStarterApi:"Show a curl example for /v1/chat/completions",pgCopyCodeLabel:"Copy",pgEmptyStreamError:"Model returned an empty response.",pgAttachImage:"Attach image",pgRemoveImage:"Remove",pgAttachDisabledTextOnly:"Text-only model — vision required for images",pgAttachDisabledNoSession:"Start a vision model to attach images",pgAttachDisabledStarting:"Available once the vision model is ready",pgAttachDisabledReconnecting:"Tunnel reconnecting — image attach paused",pgAttachDisabledStopped:"Session stopped — start a vision model to attach images",pgAttachBadType:"Unsupported image type. Use PNG, JPEG, WebP, or GIF.",pgAttachTooMany:"You can attach up to 4 images per message.",pgAttachTooLarge:"Image is still too large after resizing (max 8 MB).",pgAttachReadError:"Could not read the selected image file.",pgAttachDownscaled:"Resized",pgAttachedImagesLabel:"Attached image",
    histSessionsLabel:"Sessions",histGpuTimeLabel:"Total GPU time",histEstUnitsLabel:"Estimated units",histTokensActiveNote:"Current session counter",histThisWeekSuffix:"in last 7 days",histTimedSessionsWord:"timed sessions",histNoTimedSessions:"No completed runs yet",searchSessionsPlaceholder:"Search sessions…",histAllStatuses:"All statuses",histStatusStopped:"Stopped",histStatusExpired:"Expired",histColDate:"Date",histColDuration:"Duration",histColStatus:"Status",histColActions:"Actions",histToday:"Today",histYesterday:"Yesterday",histViewLogs:"View logs",histDelete:"Delete",histRemoveRecord:"Remove record",histNoMatches:"No sessions match your filter.",prevPage:"Previous",nextPage:"Next",settingsAccountTitle:"Account",settingsThemeSub:"Choose how LocalColab looks on this device.",settingsLangSub:"Interface language. You can switch at any time.",settingsDefaultsTitle:"Session defaults",settingsDefaultsSub:"Defaults applied to new sessions. You can override per session.",settingsNotifsSub:"Persistent history of alerts, errors, and session updates.",openAlertsBtn:"Open alerts",settingsBuildTitle:"Build",cacheSizeLabel:"Cache size",settingsAboutTitle:"About",settingsSecurityLine:"Security: local-only access, strict CSP, and no credential storage.",githubRepoBtn:"GitHub repository",refreshSignIn:"Refresh sign-in",connectedAsPrefix:"Connected as",historyTitleClean:"History",historySubtitleClean:"Review and manage your previous model sessions.",settingsTitleClean:"Settings",settingsSubtitleClean:"Manage your account, appearance, session defaults, and build.",cliVersionNoticeTitle:"Google Colab CLI version warning",cliV1MigrationTitle:"google-colab-cli 1.0.0 migration required",cliV1ConfirmBtn:"I completed colab auth & GCP setup",cliV1DisableBtn:"Disable 1.0.0 mode",cliV1EnabledToast:"1.0.0 migration mode confirmed.",cliV1DisabledToast:"1.0.0 migration mode disabled.",publicApiToggleTitle:"Provision via official Colab API",publicApiToggleHelp:"Opt-in: allocate GPUs (A100 → L4 → T4 fallback) via colaboratory.googleapis.com instead of legacy /tun/m/assign. One request per tier, no retries.",gcpQuotaProjectLabel:"GCP quota project ID",gcpQuotaProjectHelp:"Project where colaboratory.googleapis.com is enabled (sent as X-Goog-User-Project).",saveBtn:"Save",publicApiScopeWarnTitle:"Missing colaboratory scope",publicApiScopeWarnText:"Your current sign-in does not include the required colaboratory API scope. Sign out and sign in with Google again before starting a session.",publicApiGuideTitle:"One-time setup (manual)",publicApiStep1:"Select or create a Google Cloud (GCP) project and enter its Project ID above.",publicApiStep2:"Enable colaboratory.googleapis.com on that project in Cloud Console or by running:",publicApiStep3:"Make sure your Colab sign-in includes the colaboratory scope (if needed, Sign out and Sign in with Google again).",publicApiGuideSafety:"LocalColab never runs GCP setup or authentication silently and never captures codes or tokens in logs. Uses 1 request per tier with no retries; any capacity step-down is always shown explicitly.",gpuOptAuto:"AUTO (A100 → L4 → T4)",gpuOptA100:"A100 (→ L4 → T4)",gpuOptL4:"L4 (→ T4)",gpuOptT4:"T4 (no lower tier)",gpuChainHintAuto:"Fallback chain: A100 → L4 → T4 (1 request per tier on capacity refusal only; tiers that cannot fit the model are skipped).",gpuChainHintA100:"Fallback chain: A100 → L4 → T4 (tries A100 first; steps down on capacity failure only; never silent).",gpuChainHintL4:"Fallback chain: L4 → T4 (tries L4 first; steps down to T4 on capacity failure only; never silent).",gpuChainHintT4:"Chain: T4 only (no lower tier below T4; stops if T4 has no capacity).",gpuDowngradedBadge:"Downgraded",gpuDowngradeNoticeTitle:"GPU stepped down",gpuChainLabel:"GPU CHAIN",gpuAttemptAllocated:"allocated",gpuAttemptCapacity:"no capacity",gpuAttemptSkippedFit:"skipped (model too big)",gpuAttemptIneligible:"ineligible",gpuAttemptStopped:"stopped"
  },
  ar: {
    workspace:"مساحة العمل",dashboard:"لوحة التحكم",authTab:"المصادقة",authEyebrow:"المصادقة",model:"النموذج والجلسة",connection:"الاتصال",historyTab:"السجل",notificationsTab:"الإشعارات",notificationsTitle:"الإشعارات.",notificationsSubtitle:"سجل دائم للتنبيهات والأخطاء وتحديثات الجلسات.",noNotifications:"لا توجد إشعارات بعد.",markAllRead:"تحديد الكل كمقروء",clearNotifications:"مسح",historyTitle:"سجل الجلسات.",historySubtitle:"أعد تشغيل إعدادات سابقة أو أنهِ الجلسة واحذف السجل بأمان.",noHistory:"لا توجد جلسات سابقة بعد.",runAgain:"تشغيل مرة أخرى",terminateDelete:"إنهاء وحذف",terminateConfirm:"هل تريد إيقاف أي جلسة Colab نشطة لهذا السجل وحذفه؟",rerunStarted:"تمت إعادة تشغيل إعدادات الجلسة",historyDeleted:"تم حذف السجل",refresh:"تحديث",settings:"الإعدادات",localOnly:"وصول محلي فقط",privateTunnel:"SSH خاص · بدون نفق عام",disconnected:"غير متصل",overview:"نظرة عامة",dashTitle:"مساحة تشغيل النماذج بتاعتك.",dashSubtitle:"واجهة API متوافقة مع OpenAI، شغالة على GPU من Colab.",newSession:"جلسة جديدة",idleTitle:"الجلسة بدون استخدام",idleText:"مفيش طلبات حديثة. LocalColab مش هيوقف جلسة Colab تلقائيًا أبدًا.",sessionStatus:"حالة الجلسة",gpuMemory:"ذاكرة GPU",generationSpeed:"سرعة التوليد",requests:"الطلبات",tokensProcessed:"توكن تمت معالجتها",avgSpeed:"متوسط السرعة الأخير",activeSession:"الجلسة الحالية",runtimeLogs:"سجل التشغيل",liveActivity:"النشاط المباشر",copyLogs:"نسخ السجل",logsCopied:"تم نسخ السجل",logsCopyFailed:"تعذر نسخ السجل.",noLogsToCopy:"لا توجد سجلات للنسخ.",clear:"مسح",noLogs:"الأحداث ورسائل التشغيل هتظهر هنا.",quickRestart:"إعادة تشغيل سريعة",stopSession:"إيقاف الجلسة",gpu:"كارت الشاشة",modelFile:"ملف النموذج",contextLabel:"السياق",started:"بدأت في",configure:"الإعداد",modelTitle:"ابدأ جلسة Colab.",modelSubtitle:"اختار نموذج GGUF عام من Hugging Face. النموذج بيتحمل على Colab مش على جهازك.",chooseModel:"اختار نموذج",chooseModelHelp:"ابحث في Hugging Face أو اكتب معرف المستودع.",searchHf:"البحث في HUGGING FACE",search:"بحث",selectedModel:"النموذج المختار",changeModel:"تغيير النموذج",retry:"إعادة المحاولة",loadingFiles:"جاري تحميل ملفات GGUF…",orEnterRepo:"أو اكتب المستودع مباشرة",repoId:"معرّف مستودع HUGGING FACE",ggufFile:"ملف GGUF",loadFiles:"تحميل الملفات ↗",selectRepoFirst:"اكتب المستودع وحمّل ملفاته",publicOnly:"الإصدار الأول بيدعم المستودعات العامة فقط. اختار ملف GGUF واحد.",startRuntime:"تشغيل الجلسة",runtimeHelp:"LocalColab بيختار GPU وإعدادات مناسبة للـ quantization والـ context تلقائيًا.",autoGpu:"اختيار GPU تلقائي",autoGpuHelp:"بيجرب أنواع GPU المدعومة مع بدائل عند عدم التوفر",autoParallel:"التوازي التلقائي",autoParallelHelp:"الهدف 4 طلبات؛ يقل لـ2 أو 1 قبل تقليل الـ context",gpuOption:"كارت الشاشة (GPU)",gpuOptionHelp:"الوضع التلقائي AUTO يجرب A100 ← L4 ← T4. عند اختيار GPU محدد يتم تجربته أولًا، وعند نقص السعة فقط ينزل تلقائيًا للدرجة الأقل (A100 ← L4 ← T4، و L4 ← T4، ولا توجد درجة أقل من T4). طلب واحد لكل درجة بدون إعادة محاولة وبدون تخفيض صامت.",contextOption:"حجم السياق (Context)",contextOptionHelp:"عدد التوكن في الجلسة؛ القيم الأكبر تحتاج ذاكرة VRAM أكثر",parallelOption:"الطلبات المتوازية",parallelOptionHelp:"عدد الطلبات المتزامنة (وليس السياق)؛ التلقائي يتكيف تلقائيًا",notRecommended:"500k (غير موصى به)",startSession:"ابدأ الجلسة",computeNotice:"بدء الجلسة بيستهلك موارد Google Colab. مش بنشغّل جلسات أثناء الإعداد أو الاختبار.",sessionProgress:"تقدم الجلسة",startupTimeline:"مراحل التشغيل",waitingStart:"في انتظار بدء التشغيل…",gpuProvision:"تجهيز GPU",buildRuntime:"بناء أو استعادة llama.cpp",downloadModel:"تحميل النموذج إلى Colab",openTunnel:"فتح نفق SSH خاص",longOps:"تجهيز GPU والبناء والتحميل ممكن ياخدوا وقت. التقدم والسجلات هيفضلوا ظاهرين هنا.",connect:"اتصال",connectionTitle:"عنوان API المحلي.",connectionSubtitle:"استخدم بيانات الاتصال دي مع أي أداة متوافقة مع OpenAI على نفس الجهاز.",endpoint:"نقطة الاتصال",apiCredentials:"بيانات API",baseUrl:"الرابط الأساسي",modelId:"معرّف النموذج",apiKey:"مفتاح API",copy:"نسخ",copied:"تم النسخ",revealKey:"إظهار المفتاح",hideKey:"إخفاء المفتاح",rotateKey:"تغيير مفتاح API",tunnelStatus:"حالة النفق",authStatus:"تسجيل دخول COLAB",quickSetup:"إعداد سريع",useWithTools:"استخدمه مع أدواتك",envHelp:"ضيف الرابط الأساسي ومفتاح API في أداة متوافقة مع OpenAI.",keepPrivate:"خلي المفتاح خاص.",keepPrivateText:"المفتاح بيحمي API المحلي. متشاركش الرابط أو المفتاح مع أي حد.",preferences:"التفضيلات",settingsTitle:"الإعدادات وتسجيل الدخول.",settingsSubtitle:"إدارة الوصول إلى Colab والكاش المحلي وتفضيلات الواجهة.",colabAuthentication:"تسجيل الدخول إلى Google Colab",authHelp:"استخدم تسجيل الدخول الرسمي من Colab CLI. LocalColab مش بيطلب باسورد Google أو الكوكيز.",storageErrorTitle:"خطأ في تخزين بيانات الدخول",signInColab:"تسجيل الدخول باستخدام Google",withGoogleNotApp:"مع Google وليس مع التطبيق",signOut:"تسجيل الخروج",signOutConfirmActive:"في جلسة Colab شغالة حاليًا. هل تريد إيقافها قبل تسجيل الخروج لتجنب بقاء الجلسة معلقة؟",signOutForceConfirm:"تعذر التأكد من إيقاف جلسة Colab. قد لا يزال GPU يعمل في Colab. هل تريد تسجيل الخروج على أي حال؟",signedOutToast:"تم تسجيل الخروج من Google Colab",authCodeLabel:"كود التفويض من GOOGLE",verifyCode:"تحقق",authHint:"هيظهر هنا تسجيل دخول عن طريق المتصفح. ممنوع تلصق الباسورد أو الكوكيز أو بيانات الجلسة.",buildCache:"كاش بناء llama.cpp",cacheHelp:"نسخ البناء المثبتة بتتحمل مباشرة داخل Colab بشكل افتراضي. الكاش المحلي بيُستخدم فقط كبديل احتياطي لو التحميل داخل Colab فشل.",cacheLocation:"الكاش المحلي",llamaBuildsTitle:"بناء llama.cpp",llamaBuildsHelp:"اختياري: تحميل مسبق لنسخ البناء المثبتة (b13514) لكروت Colab T4 و L4 و A100 كبديل احتياطي عند تعذر التحميل.",buildDownloaded:"تم التحميل",buildNotDownloaded:"غير محمل",downloadBuild:"تحميل",redownloadBuild:"إعادة التحميل",downloadingBuild:"جاري التحميل…",driveUpload:"نسخة اختيارية على Google Drive",driveHelp:"بعد البناء، تقدر تنسخ ملف البناء إلى Google Drive. الخطوة دي اختيارية ويمكن تخطيها.",appearance:"المظهر",appearanceHelp:"اختار اللغة والثيم المفضلين.",language:"اللغة",theme:"الثيم",aboutText:"مشروع مستقل، غير تابع لـ Google أو معتمد منها. للاستخدام الشخصي فقط، وليس لبيع أو مشاركة الوصول.",footerNote:"مشروع مستقل · استخدام شخصي فقط",signedOut:"غير مسجل الدخول",authenticated:"تم تسجيل الدخول",notCached:"غير محفوظ",cached:"محفوظ",ready:"جاهز",error:"خطأ",running:"يعمل",stale:"الاتصال انقطع",provisioning:"تجهيز الموارد",working:"قيد التنفيذ",connecting:"الاتصال",reconnecting:"إعادة الاتصال",stop:"إيقاف",searching:"جاري البحث…",loading:"جاري التحميل…",copyDone:"تم النسخ",keyRotated:"تم تغيير مفتاح API",saved:"تم حفظ الإعدادات",modelSelectError:"اختار مستودع وملف GGUF الأول.",repoRequired:"اكتب معرف مستودع Hugging Face صحيح.",filesLoaded:"تم تحميل ملفات GGUF",noGguf:"مفيش ملفات GGUF في المستودع العام ده.",authStarted:"بدأ تسجيل الدخول الرسمي إلى Colab",enterAuthCode:"اكتب كود التفويض اللي ظهر من Google.",codeSent:"تم إرسال كود التفويض",starting:"بدأ تشغيل الجلسة",stopConfirm:"توقف جلسة Colab الحالية؟ ده هيحرر موارد GPU.",sessionStopped:"تم إيقاف الجلسة",stopFailed:"تعذر التأكد من إيقاف الجلسة. راجع سجل التشغيل.",restartConfirm:"تعيد تشغيل نفس النموذج على جلسة Colab جديدة؟",keyConfirm:"تغير مفتاح API المحلي؟ الأدوات الحالية هتحتاج المفتاح الجديد.",publicOnlyError:"الإصدار الأول بيدعم مستودعات Hugging Face العامة فقط.",usagePreset:"وضع الاستخدام",presetCustomized:"مخصص",presetAgent:"وكيل / برمجة",presetAgentDesc:"سياق ديناميكي · حتى قناتين، أكبر سياق لكل طلب · كاش البرومبت مفعّل",presetChat:"محادثة",presetChatDesc:"4 قنوات متوازية · سياق متوازن · كاش البرومبت مفعّل",promptCachingOption:"كاش البرومبت (Prompt caching)",promptCachingHelp:"إعادة استخدام KV cache للأجزاء المشتركة لتسريع المحادثات والوكلاء",recommendedModels:"نماذج موصى بها لكارت الشاشة",recAutoNote:"الوضع AUTO يجرب A100 ← L4 ← T4؛ نعرض النماذج المتوافقة مع T4 كحد أدنى حتى التخصيص",recVerified:"تم التحقق من الأحجام في",recCtxLabel:"سياق",recHeadroomLabel:"هامش VRAM",recSlotsLabel:"قنوات",recSlotLabel:"قناة",elapsedTime:"المدة المنقضية",estComputeUnits:"تقدير وحدات الحوسبة",costEstimateNote:"نطاق تقديري تقريبي · Colab لا يوفّر الاستهلاك الدقيق",roughEstSuffix:"تقدير تقريبي",lastPromptLabel:"آخر طلب",promptShortLabel:"برومبت",cachedShortLabel:"مخبّأ",idleAutoStopTitle:"الإيقاف التلقائي عند الخمول",idleAutoStopHelp:"مفعّل افتراضيًا (30 دقيقة). يوقف جلسة Colab تلقائيًا بعد N دقيقة من الخمول مع عدّ تنازلي ظاهر أولًا؛ ويمكنك تغييره أو تعطيله.",idleAutoStopToggle:"إيقاف تلقائي عند الخمول",idleAutoStopToggleHelp:"يستخدم مسار الإيقاف النظيف الحالي ويلتغي تلقائيًا عند وصول أي طلب جديد",idleAutoStopMinutes:"مهلة الخمول",idleAutoStopBannerTitle:"الجلسة خاملة — عدّ تنازلي للإيقاف التلقائي",idleAutoStopBannerText:"مفيش طلبات حديثة. سيتم إيقاف الجلسة عند انتهاء العدّ التنازلي — أي طلب جديد يلغيه.",presetSelected:"محدد",stateOn:"مفعّل",stateOff:"متوقف",useThisModel:"استخدام هذا النموذج",modelSelected:"محدد",recLoading:"جاري تحميل النماذج الموصى بها…",recEmpty:"لا توجد نماذج مقترحة مناسبة لهذا الكارت. ابحث في Hugging Face أو أدخل المستودع أدناه.",recError:"تعذر تحميل النماذج الموصى بها.",themeLight:"فاتح",themeDark:"داكن",langSwitchLabel:"EN",
    brandTagline:"شغّل الذكاء الاصطناعي محليًا على GPU من Colab",navModel:"النموذج",navSession:"الجلسة",navPlayground:"ساحة التجربة",gpuRuntime:"موارد GPU",docsSupport:"التوثيق والدعم",alertsLabel:"التنبيهات",modelEyebrow:"النموذج",speedEyebrow:"السرعة",sessionProgressTitle:"تقدم الجلسة",stepAuth:"المصادقة",stepProvision:"تخصيص GPU",stepBuild:"تحميل البناء",stepModel:"تحميل النموذج",stepTunnel:"تشغيل الخادم والنفق",viewSessionDetails:"عرض تفاصيل الجلسة",runtimeLabel:"مدة التشغيل",liveMetrics:"المؤشرات المباشرة",tokensGenerated:"التوكنات المولدة",requestsTitle:"الطلبات",thisSession:"هذه الجلسة",metricsFooterNote:"تقدير تقريبي أثناء نشاط الجلسة",viewHistory:"عرض السجل",logsTitle:"السجلات",filterLogs:"تصفية السجلات…",autoScroll:"تمرير تلقائي",sessionStatusTitle:"الجلسة الحالية",playgroundSoonTitle:"ساحة التجربة غير متاحة بعد",playgroundSoonText:"تحدث مع نموذجك المحلي مباشرة داخل LocalColab. سيتم تفعيل هذه الصفحة في تحديث لاحق.",composerPlaceholder:"اكتب رسالة للنموذج…",composerDisabledReason:"المحادثة غير متاحة بعد.",sendLabel:"إرسال",noRuntime:"لا يوجد GPU",noActiveSession:"لا توجد جلسة نشطة",connectedLabel:"متصل",idleLabel:"خامل",startingLabel:"قيد التشغيل",notSignedIn:"غير مسجل الدخول",signedInToColab:"مسجل في Colab",officialColabCli:"Colab CLI الرسمي",noGpu:"لا يوجد GPU",waitingSession:"في انتظار جلسة",noModelRunning:"لا يوجد نموذج يعمل",selectModelHint:"اختر نموذج GGUF للبدء",loadedAndActive:"محمّل ونشط",downloadingLabel:"جاري التحميل…",dynamicContextSizing:"تحجيم السياق ديناميكيًا",nativeContextLimit:"حد السياق الأصلي للنموذج",noActiveColabSession:"لا توجد جلسة Colab نشطة",signInRequired:"يتطلب تسجيل الدخول",signedInColabSub:"تم تسجيل الدخول إلى Google Colab",awaitingCodeSub:"أدخل كود التفويض",waitingStartShort:"في انتظار البدء",llamaRuntimeSub:"بيئة تشغيل llama.cpp",serverTunnelSub:"llama-server · نفق SSH خاص",endpointHealthy:"نقطة الاتصال سليمة",activeBadge:"نشط",waitingBadge:"انتظار",streamingLive:"بث مباشر",linesWord:"أسطر",lineWord:"سطر",dashRunningSub:"شغّل نماذج الذكاء الاصطناعي محليًا على GPU من Colab.",sessionSubtitle:"راقب الجلسة النشطة ومراحل التشغيل وأدوات التحكم.",playgroundSubtitle:"تحدث مع نموذجك المحلي مباشرة داخل LocalColab.",authSubtitle:"فوّض الوصول إلى Google Colab عبر التدفق الرسمي للـ CLI.",slotsWord:"قنوات",slotWord:"قناة",tokensPerSlot:"توكن / قناة",liveLabel:"مباشر",sessionPrefix:"جلسة",startedLabel:"بدأت منذ",agoLabel:"",
    hfRepoLabel:"مستودع Hugging Face",searchRepoPlaceholder:"ابحث في Hugging Face أو أدخل owner/model-name…",ggufFileLabel:"ملف GGUF",recommendedBadge:"موصى به",viewAllModels:"عرض جميع النماذج",usagePresetTitle:"وضع الاستخدام",usagePresetSub:"كيف يوزع LocalColab السياق بين الطلبات.",runtimeOptionsTitle:"خيارات التشغيل",chipAgentSlots:"حتى قناتين",autoCtxChip:"سياق تلقائي",chipChatSlots:"4 قنوات",balancedChip:"متوازن",allModelsTitle:"جميع النماذج",allModelsSubtitle:"اختر نموذجًا موثقًا لتحميله وتشغيله في جلسة Colab.",backToRecommended:"العودة للموصى بها",searchModelsPlaceholder:"ابحث في النماذج…",sortLabel:"ترتيب:",sortRecommended:"الموصى بها",sortSizeAsc:"الحجم: الأصغر",sortSizeDesc:"الحجم: الأكبر",sortContextDesc:"السياق: الأعلى",sortNameAsc:"الاسم: أ–ي",filterAll:"الكل",filterFits:"يناسب",filterCoding:"برمجة",filterChat:"محادثة",filterVision:"رؤية",visionBadge:"رؤية",filterSmall:"صغير",modelsWord:"نماذج",modelWord:"نموذج",colModel:"النموذج",colSize:"الحجم",colContext:"السياق",colGpuFit:"التوافق",fitsYourGpu:"يناسب الكارت",tooLargeFor:"كبير على",catalogFooterNote:"أحجام GGUF موثقة من Hugging Face · يتم تحميلها مباشرة داخل جلسة Colab.",noMatchingModels:"لا توجد نماذج تطابق البحث أو الفلتر الحالي.",resetFilters:"إعادة ضبط الفلاتر",ofVram:"من VRAM",contextWord:"سياق",ggufBestFitHint:"توازن مثالي بين الجودة والسرعة — الخيار الموصى به.",ggufCustomHint:"تم اختيار ملف GGUF مخصص. تأكد من توافق VRAM قبل البدء.",
    restartLabel:"إعادة تشغيل",startupProgressTitle:"تقدم التشغيل",runtimeCardTitle:"بيئة التشغيل",stepDownloadBuildColab:"تحميل بناء llama.cpp داخل Colab",stepStartServer:"تشغيل llama-server",stepOpenTunnel:"فتح نفق SSH خاص",readyAccepting:"النموذج جاهز لاستقبال الطلبات",modelServerReady:"خادم النموذج جاهز",startingSessionTitle:"جاري تشغيل جلسة Colab…",reconnectingSessionTitle:"جاري إعادة توصيل النفق…",sessionErrorTitle:"خطأ في الجلسة",idleAutoStopPrompt:"إيقاف الجلسة تلقائيًا عند الخمول لمدة:",minutesWord:"دقيقة",openaiApiTitle:"واجهة متوافقة مع OpenAI",openaiApiSub:"استخدم نقطة الاتصال هذه مع أي أداة تدعم صيغة OpenAI API.",localServerRunning:"● الخادم المحلي يعمل",localOnlyIdle:"محلي فقط",keepPrivateInline:"احفظ هذا المفتاح سريًا — يعمل على هذا الجهاز فقط.",connectToolsTitle:"وصّل أدواتك",connectToolsSub:"اختر أداة لعرض إعداداتها الجاهزة للنسخ.",pasteIntoTool:"الصق هذا الإعداد في إعدادات الأداة.",lastLatencyLabel:"آخر معالجة أولية",requestsSessionLabel:"طلبات هذه الجلسة",cacheHitRateLabel:"نسبة إصابة الكاش",tunnelConnectedTitle:"نفق SSH الخاص متصل",tunnelReconnectingTitle:"جاري إعادة توصيل نفق SSH",tunnelDisconnectedTitle:"نفق SSH الخاص غير متصل",kiloSub:"وكيل VS Code · إعدادات API",continueSub:"VS Code · config.yaml",openWebUiSub:"واجهة ويب · إعدادات الإدارة",privateSshSub:"SSH خاص · محلي فقط",sessionIdLabel:"معرّف الجلسة",
    newChat:"محادثة جديدة",pgPrivacyNote:"في الذاكرة فقط · لا يُحفظ ولا يُسجَّل",pgStateReady:"جاهز",pgStateNoSession:"لا توجد جلسة",pgStateStarting:"قيد التشغيل",pgStateReconnecting:"إعادة الاتصال",pgStateStopped:"متوقفة",pgEmptyReadyTitle:"ابدأ محادثة جديدة",pgEmptyReadySub:"تصل الردود بثًّا مباشرًا من جلسة Colab GPU النشطة. يبقى السجل في هذه الصفحة فقط.",pgEmptyNoSessionTitle:"لا توجد جلسة نموذج نشطة",pgEmptyNoSessionSub:"شغّل جلسة Colab GPU أولًا للتحدث مع نموذجك المحلي في ساحة التجربة.",pgEmptyStartingTitle:"جاري تشغيل الجلسة…",pgEmptyReconnectingTitle:"جاري إعادة توصيل النفق…",pgEmptyReconnectingSub:"انقطع نفق SSH الخاص مؤقتًا. ستُفتح المحادثة تلقائيًا عند عودة الاتصال.",pgEmptyStoppedTitle:"توقفت الجلسة",pgEmptyStoppedSub:"توقفت جلسة النموذج أو واجهت خطأً. راجع تفاصيل الجلسة أو ابدأ جلسة جديدة للمتابعة.",pgReasonReady:"Enter للإرسال · Shift + Enter لسطر جديد",pgReasonStreaming:"جاري توليد الرد… اضغط إيقاف للإلغاء.",pgReasonNoSession:"لا توجد جلسة نشطة — ابدأ جلسة لتفعيل المحادثة.",pgReasonStarting:"الجلسة قيد التشغيل — ستُتاح المحادثة عند الجاهزية.",pgReasonReconnecting:"جاري إعادة توصيل النفق — انتظر لحظة…",pgReasonStopped:"الجلسة متوقفة أو غير متاحة — أعد التشغيل أو ابدأ جلسة جديدة.",chooseModelBtn:"اختر نموذجًا",viewSessionBtn:"عرض الجلسة",stopGeneration:"إيقاف",noModelShort:"لا يوجد نموذج",youBadge:"أنت",generatingLive:"جاري التوليد…",stoppedBadge:"تم الإيقاف",errorBadge:"خطأ",tokensWord:"توكن",pgStarterCsv:"اكتب دالة Python لقراءة ملف CSV",pgStarterCache:"اشرح التخزين المؤقت KV prompt caching ببساطة",pgStarterApi:"اعرض مثال curl للرابط /v1/chat/completions",pgCopyCodeLabel:"نسخ",pgEmptyStreamError:"أرجع النموذج ردًا فارغًا.",pgAttachImage:"إرفاق صورة",pgRemoveImage:"إزالة",pgAttachDisabledTextOnly:"نموذج نصي فقط — يتطلب نموذج رؤية لإرفاق الصور",pgAttachDisabledNoSession:"شغّل نموذج رؤية لإرفاق الصور",pgAttachDisabledStarting:"متاح بعد جاهزية نموذج الرؤية",pgAttachDisabledReconnecting:"جاري إعادة توصيل النفق — إرفاق الصور متوقف مؤقتًا",pgAttachDisabledStopped:"الجلسة متوقفة — شغّل نموذج رؤية لإرفاق الصور",pgAttachBadType:"صيغة صورة غير مدعومة. استخدم PNG أو JPEG أو WebP أو GIF.",pgAttachTooMany:"يمكنك إرفاق حتى 4 صور لكل رسالة.",pgAttachTooLarge:"حجم الصورة لا يزال كبيرًا بعد التصغير (الحد الأقصى 8 ميجابايت).",pgAttachReadError:"تعذّر قراءة ملف الصورة المحدد.",pgAttachDownscaled:"تم التصغير",pgAttachedImagesLabel:"صورة مرفقة",
    histSessionsLabel:"الجلسات",histGpuTimeLabel:"إجمالي وقت GPU",histEstUnitsLabel:"الوحدات التقديرية",histTokensActiveNote:"عدّاد الجلسة الحالية",histThisWeekSuffix:"آخر 7 أيام",histTimedSessionsWord:"جلسات محسوبة الوقت",histNoTimedSessions:"لا توجد جلسات مكتملة بعد",searchSessionsPlaceholder:"ابحث في الجلسات…",histAllStatuses:"كل الحالات",histStatusStopped:"متوقفة",histStatusExpired:"منتهية",histColDate:"التاريخ",histColDuration:"المدة",histColStatus:"الحالة",histColActions:"الإجراءات",histToday:"اليوم",histYesterday:"أمس",histViewLogs:"عرض السجل",histDelete:"حذف",histRemoveRecord:"إزالة السجل",histNoMatches:"لا توجد جلسات تطابق الفلتر الحالي.",prevPage:"السابق",nextPage:"التالي",settingsAccountTitle:"الحساب",settingsThemeSub:"اختر مظهر LocalColab على هذا الجهاز.",settingsLangSub:"لغة الواجهة. يمكنك التبديل في أي وقت.",settingsDefaultsTitle:"إعدادات الجلسة الافتراضية",settingsDefaultsSub:"تُطبَّق على الجلسات الجديدة ويمكن تعديلها لكل جلسة.",settingsNotifsSub:"سجل دائم للتنبيهات والأخطاء وتحديثات الجلسات.",openAlertsBtn:"فتح التنبيهات",settingsBuildTitle:"البناء (Build)",cacheSizeLabel:"حجم الكاش",settingsAboutTitle:"حول",settingsSecurityLine:"الأمان: وصول محلي فقط، وسياسة CSP صارمة، ودون تخزين بيانات الاعتماد.",githubRepoBtn:"مستودع GitHub",refreshSignIn:"تحديث الدخول",connectedAsPrefix:"متصل بحساب",historyTitleClean:"السجل",historySubtitleClean:"راجع جلسات النماذج السابقة وقم بإدارتها.",settingsTitleClean:"الإعدادات",settingsSubtitleClean:"أدر حسابك والمظهر وإعدادات الجلسة الافتراضية والبناء.",cliVersionNoticeTitle:"تحذير إصدار Google Colab CLI",cliV1MigrationTitle:"مطلوب الترحيل إلى google-colab-cli 1.0.0",cliV1ConfirmBtn:"أكملت إعداد colab auth ومشروع GCP",cliV1DisableBtn:"تعطيل وضع 1.0.0",cliV1EnabledToast:"تم تأكيد وضع الترحيل 1.0.0.",cliV1DisabledToast:"تم تعطيل وضع الترحيل 1.0.0.",publicApiToggleTitle:"التخصيص عبر واجهة Colab الرسمية",publicApiToggleHelp:"خيار اختياري: يطلب كروت GPU (بتدرج A100 ← L4 ← T4) عبر colaboratory.googleapis.com بدلًا من /tun/m/assign القديم. طلب واحد لكل درجة بدون إعادة محاولة.",gcpQuotaProjectLabel:"معرّف مشروع الحصة على GCP",gcpQuotaProjectHelp:"المشروع المفعّل عليه colaboratory.googleapis.com (يُرسل في ترويسة X-Goog-User-Project).",saveBtn:"حفظ",publicApiScopeWarnTitle:"صلاحية colaboratory مفقودة",publicApiScopeWarnText:"تسجيل الدخول الحالي لا يتضمن صلاحية colaboratory المطلوبة. سجّل الخروج وأعد تسجيل الدخول بحساب Google قبل بدء الجلسة.",publicApiGuideTitle:"إعداد لمرة واحدة (يدوي)",publicApiStep1:"اختر أو أنشئ مشروع Google Cloud (GCP) وأدخل معرّف المشروع (Project ID) أعلاه.",publicApiStep2:"فعّل خدمة colaboratory.googleapis.com في هذا المشروع من Cloud Console أو عبر الأمر:",publicApiStep3:"تأكد أن تسجيل الدخول يتضمن صلاحية colaboratory (عند الحاجة، سجّل الخروج ثم سجّل الدخول بـ Google مرة أخرى).",publicApiGuideSafety:"لا ينفّذ LocalColab أي إعداد GCP أو مصادقة في الخلفية ولا يلتقط الأكواد أو الرموز في السجلات. يرسل طلبًا واحدًا لكل درجة بدون إعادة محاولة، وأي نزول لدرجة أقل يظهر بوضوح للمستخدم.",gpuOptAuto:"AUTO (A100 → L4 → T4)",gpuOptA100:"A100 (→ L4 → T4)",gpuOptL4:"L4 (→ T4)",gpuOptT4:"T4 (لا توجد درجة أقل)",gpuChainHintAuto:"سلسلة البدائل: A100 ← L4 ← T4 (طلب واحد لكل درجة عند نقص السعة فقط؛ يتم تخطي أي كارت لا يكفي لحجم النموذج).",gpuChainHintA100:"سلسلة البدائل: A100 ← L4 ← T4 (يجرب A100 أولًا ثم ينزل عند نقص السعة فقط؛ ليس صامتًا أبدًا).",gpuChainHintL4:"سلسلة البدائل: L4 ← T4 (يجرب L4 أولًا ثم ينزل إلى T4 عند نقص السعة فقط؛ ليس صامتًا أبدًا).",gpuChainHintT4:"السلسلة: T4 فقط (لا توجد درجة أقل من T4؛ يتوقف عند نقص السعة).",gpuDowngradedBadge:"تم التخفيض",gpuDowngradeNoticeTitle:"تم النزول لدرجة GPU أقل",gpuChainLabel:"سلسلة GPU",gpuAttemptAllocated:"تم التخصيص",gpuAttemptCapacity:"لا توجد سعة",gpuAttemptSkippedFit:"تم التخطي (النموذج أكبر من VRAM)",gpuAttemptIneligible:"غير مؤهل",gpuAttemptStopped:"توقف"
  }
};

let currentLang = "en";
let apiKeyValue = "";
let keyVisible = false;
let notifyTimer;
let seenNotifIds = new Set();
let socket;
let searchResults = [];
let loadedFiles = [];
let loadedRepoId = "";
let loadedRepoVision = false;
let loadedMmproj = null;
let loadedMmprojFiles = [];
let repoLoadTimer = null;
let lastOpenedAuthUrl = "";
let pasteVerifyTimer = null;
let lastAutoSubmittedCode = "";
let authSubmitting = false;
let currentAuthState = {};
let currentSessionState = {};
let currentUsagePreset = "agent";
let lastRecPayload = null;
let lastRecTierKey = "";
let lastRecError = "";
let lastRecGpu = "AUTO";
let highlightTimer = null;
let lastStateData = null;
const LIVE_METRICS_WINDOW_SEC = 60;
let speedSamples = [];
let lastSampleSessionKey = "";
let streamConnected = false;
let hadSocketDisconnect = false;
let lastLoadedRecommendedFilename = "";
let catalogFilter = "all";
let catalogSearch = "";
let catalogSort = "recommended";
let playgroundMessages = [];
let playgroundPendingImages = [];
let playgroundAttachSeq = 0;
let playgroundStreaming = false;
let playgroundAbortController = null;
let playgroundHadActiveSession = false;
let playgroundMsgSeq = 0;
const PG_MAX_ATTACH_IMAGES = 4;
const PG_MAX_IMAGE_DIM = 1280;
const PG_DOWNSCALE_FILE_BYTES = 1.5 * 1024 * 1024;
const PG_MAX_IMAGE_BYTES = 8 * 1024 * 1024;
const PG_ALLOWED_IMAGE_TYPES = new Set(["image/png", "image/jpeg", "image/webp", "image/gif"]);
let historyEntries = [];
let historySearch = "";
let historyStatusFilter = "all";
let historySortDesc = true;
let historyPage = 1;
const HISTORY_PAGE_SIZE = 10;
const VALID_TABS = new Set(["dashboard", "model", "all-models", "session", "playground", "connection", "history", "settings", "auth", "notifications"]);
const GPU_CU_RANGES = { T4: [1.5, 2.5], L4: [4.0, 6.0], A100: [10.0, 15.0] };
function resolveClientGpuTier(gpu, gpuName){
  for(const raw of [gpu,gpuName]){
    const up=String(raw||"").trim().toUpperCase();
    if(up==="A100"||up.includes("A100"))return "A100";
    if(up==="L4"||up.includes("L4"))return "L4";
    if(up==="T4"||up.includes("T4"))return "T4";
  }
  return null;
}
function formatGpuAttemptStatus(att){
  const st=String(att?.status||"").toLowerCase();
  const reason=att?.reason?` (${att.reason})`:"";
  if(st==="allocated")return t("gpuAttemptAllocated");
  if(st==="capacity")return `${t("gpuAttemptCapacity")}${reason}`;
  if(st==="skipped_fit")return t("gpuAttemptSkippedFit");
  if(st==="ineligible")return t("gpuAttemptIneligible");
  if(st==="stopped")return `${t("gpuAttemptStopped")}${reason}`;
  return st||"—";
}
function updateGpuFallbackHints(selectedOverride=null){
  const selModel=String(selectedOverride||$("gpu-selection")?.value||"AUTO").toUpperCase();
  const keyMap={AUTO:"gpuChainHintAuto",A100:"gpuChainHintA100",L4:"gpuChainHintL4",T4:"gpuChainHintT4"};
  const text=t(keyMap[selModel]||"gpuChainHintAuto");
  for(const id of ["gpu-fallback-hint","settings-gpu-fallback-hint"]){
    const el=$(id);
    if(el)el.textContent=text;
  }
}
function formatElapsed(totalSeconds){
  const sec=Math.max(0,Math.floor(Number(totalSeconds||0)));
  const h=Math.floor(sec/3600);
  const m=Math.floor((sec%3600)/60);
  const s=sec%60;
  const pad=(n)=>String(n).padStart(2,"0");
  return `${pad(h)}:${pad(m)}:${pad(s)}`;
}
function renderLiveSessionTimers(){
  const s=currentSessionState||{};
  const elapsedEl=$("detail-elapsed");
  const costEl=$("detail-cost-estimate");
  const sessElapsedEl=$("session-elapsed");
  const sessCostEl=$("session-cost-estimate");
  const active=(s.status==="running"||s.status==="reconnecting")&&!!s.started_at;
  if(!active){
    if(elapsedEl)elapsedEl.textContent="—";
    if(costEl)costEl.textContent="—";
    if(sessElapsedEl)sessElapsedEl.textContent="—";
    if(sessCostEl)sessCostEl.textContent="—";
    return;
  }
  const startedMs=Date.parse(s.started_at);
  if(Number.isNaN(startedMs)){
    if(elapsedEl)elapsedEl.textContent="—";
    if(costEl)costEl.textContent="—";
    if(sessElapsedEl)sessElapsedEl.textContent="—";
    if(sessCostEl)sessCostEl.textContent="—";
    return;
  }
  const elapsedSec=Math.max(0,Math.floor((Date.now()-startedMs)/1000));
  const formatted=formatElapsed(elapsedSec);
  if(elapsedEl)elapsedEl.textContent=formatted;
  if(sessElapsedEl)sessElapsedEl.textContent=formatted;
  const tier=resolveClientGpuTier(s.gpu,s.gpu_name);
  const range=tier?GPU_CU_RANGES[tier]:null;
  let costText="—";
  if(range){
    const hours=elapsedSec/3600;
    const lo=(hours*range[0]).toFixed(2);
    const hi=(hours*range[1]).toFixed(2);
    costText=`~${lo}–${hi} CU (${t("roughEstSuffix")})`;
  }
  if(costEl)costEl.textContent=costText;
  if(sessCostEl)sessCostEl.textContent=costText;
  renderMetricsChart();
}
function renderIdleBanner(){
  const banner=$("idle-warning");
  const titleEl=$("idle-warning-title");
  const textEl=$("idle-warning-text");
  const pill=$("idle-countdown-pill");
  if(!banner)return;
  const s=currentSessionState||{};
  const deadlineRaw=s.idle_auto_stop_deadline;
  if(deadlineRaw){
    const dlMs=Date.parse(deadlineRaw);
    const remSec=Number.isNaN(dlMs)?Math.max(0,Number(s.idle_auto_stop_countdown_seconds||0)):Math.max(0,Math.ceil((dlMs-Date.now())/1000));
    const m=Math.floor(remSec/60);
    const sec=remSec%60;
    const formatted=`${String(m).padStart(2,"0")}:${String(sec).padStart(2,"0")}`;
    banner.hidden=false;
    if(titleEl)titleEl.textContent=t("idleAutoStopBannerTitle");
    if(textEl)textEl.textContent=t("idleAutoStopBannerText");
    if(pill){pill.hidden=false;pill.textContent=formatted;}
    return;
  }
  if(s.idle_warning){
    banner.hidden=false;
    if(titleEl)titleEl.textContent=t("idleTitle");
    if(textEl)textEl.textContent=t("idleText");
    if(pill){pill.hidden=true;pill.textContent="";}
    return;
  }
  banner.hidden=true;
  if(pill){pill.hidden=true;pill.textContent="";}
}
const USAGE_PRESETS = {
  agent: { context_size: "AUTO", parallel_requests: "AUTO", prompt_caching: true },
  chat: { context_size: "AUTO", parallel_requests: "4", prompt_caching: true },
};
const stageOrder = ["provisioning", "bootstrapping", "downloading_build", "restoring_build", "building", "downloading_model", "starting_server", "saving_build", "connecting_tunnel", "running"];

function t(key){return translations[currentLang]?.[key] || translations.en[key] || key;}
function updateNotifBadge(count){
  const badge=$("notif-badge");
  const n=Number(count||0);
  badge.hidden=n<=0;
  badge.textContent=n>99?"99+":String(n);
}
function renderNotifications(items){
  const list=$("notifications-list");
  list.replaceChildren();
  if(!items||!items.length){
    const empty=document.createElement("div");
    empty.className="panel empty-state";
    const icon=document.createElement("span");icon.textContent="◔";
    const p=document.createElement("p");p.textContent=t("noNotifications");
    empty.append(icon,p);
    list.append(empty);
    return;
  }
  for(const item of items){
    const row=document.createElement("article");
    row.className=`panel notif-row ${item.read?"":"notif-unread"}`;
    const dot=document.createElement("span");
    dot.className=`notif-dot notif-dot-${item.level||"info"}`;
    const body=document.createElement("div");
    body.className="notif-body";
    const p=document.createElement("p");
    p.textContent=item.message||"";
    const small=document.createElement("small");
    small.textContent=formatTime(item.created_at);
    body.append(p,small);
    row.append(dot,body);
    list.append(row);
  }
}
async function loadNotifications(){
  if(uiLocked)return;
  try{
    const data=await api("/api/notifications");
    updateNotifBadge(data.unread_count);
    renderNotifications(data.items||[]);
  }catch{}
}
async function markAllNotificationsRead(){
  try{
    const data=await api("/api/notifications/read",{method:"POST"});
    updateNotifBadge(data.unread_count||0);
    await loadNotifications();
  }catch(e){notify(e.message,"error");}
}
async function clearAllNotifications(){
  try{
    const data=await api("/api/notifications",{method:"DELETE"});
    updateNotifBadge(data.unread_count||0);
    renderNotifications([]);
  }catch(e){notify(e.message,"error");}
}
function notify(message, level="info", options={persist:true}){
  const text=String(message||"");
  if(!text)return;
  const lvl=["info","success","warning","error"].includes(level)?level:"info";
  const el=$("toast");
  el.textContent=text;
  el.className=`toast show toast-${lvl}`;
  clearTimeout(notifyTimer);
  notifyTimer=setTimeout(()=>el.classList.remove("show"),5000);
  if(options.persist!==false&&!uiLocked){
    api("/api/notifications",{method:"POST",body:JSON.stringify({message:text,level:lvl})}).then(res=>{
      if(res?.notification?.id)seenNotifIds.add(res.notification.id);
      if(typeof res?.unread_count==="number")updateNotifBadge(res.unread_count);
      loadNotifications();
    }).catch(()=>{});
  }
}
let uiLocked = false;
function isValidGoogleAuthUrl(value){
  if(!value||typeof value!=="string")return false;
  try{
    const parsed=new URL(value);
    return parsed.protocol==="https:"&&parsed.hostname==="accounts.google.com"&&!parsed.username&&!parsed.password&&(parsed.port===""||parsed.port==="443");
  }catch{return false;}
}
function showUnlock(message=""){
  uiLocked=true;
  $("admin-unlock").hidden=false;
  const err=$("admin-unlock-error");
  err.hidden=!message;
  err.textContent=message;
}
function hideUnlock(){
  uiLocked=false;
  $("admin-unlock").hidden=true;
  $("admin-unlock-error").hidden=true;
  $("admin-token-input").value="";
}
function api(path, options={}){
  return fetch(path,{...options,credentials:"same-origin",headers:{"Content-Type":"application/json","X-LocalColab-Request":"1",...(options.headers||{})}}).then(async r=>{
    let data={};
    try{data=await r.json();}catch{}
    if(r.status===401&&data.detail?.code==="admin_auth_required"){showUnlock();throw new Error(data.detail.message||"Admin authentication required.");}
    if(!r.ok){const err=new Error(data.detail?.message||data.detail||data.error?.message||`Request failed (${r.status})`);err.status=r.status;err.code=data.detail?.code||data.error?.code;throw err;}
    return data;
  });
}
let currentActiveSection = "dashboard";
function sectionTitle(name){
  const titles={
    dashboard:t("dashboard"),
    auth:t("authTab"),
    model:t("navModel"),
    "all-models":t("allModelsTitle"),
    session:t("navSession"),
    playground:t("navPlayground"),
    connection:t("connection"),
    history:t("historyTab"),
    notifications:t("notificationsTab"),
    settings:t("settings"),
  };
  return titles[name]||name;
}
function sectionSubtitle(name){
  const s=currentSessionState||{};
  if(name==="dashboard"){
    if(s.status==="running"&&s.repo_id){
      const modelShort=String(s.repo_id).split("/").pop()||s.repo_id;
      return currentLang==="ar"?`تشغيل ${modelShort} محليًا على GPU من Colab.`:`Running ${modelShort} locally on your Colab GPU.`;
    }
    return t("dashRunningSub");
  }
  const map={
    model:t("modelSubtitle"),
    "all-models":t("allModelsSubtitle"),
    session:t("sessionSubtitle"),
    playground:t("playgroundSubtitle"),
    connection:t("connectionSubtitle"),
    history:t("historySubtitle"),
    notifications:t("notificationsSubtitle"),
    settings:t("settingsSubtitle"),
    auth:t("authSubtitle"),
  };
  return map[name]||"";
}
function renderPageHeader(){
  const titleEl=$("page-title");
  if(titleEl)titleEl.textContent=sectionTitle(currentActiveSection);
  const subEl=$("page-subtitle");
  if(subEl)subEl.textContent=sectionSubtitle(currentActiveSection);
}
function setActiveNav(name){
  const target=VALID_TABS.has(name)?name:"dashboard";
  currentActiveSection=target;
  const navTarget=target==="all-models"?"model":target;
  document.querySelectorAll(".nav-item[data-tab]").forEach(b=>{
    const active=b.dataset.tab===navTarget;
    b.classList.toggle("active",active);
    if(active)b.setAttribute("aria-current","page");
    else b.removeAttribute("aria-current");
  });
  const authCard=$("sidebar-auth-card");
  if(authCard)authCard.classList.toggle("is-active",target==="auth");
  const notifBtn=$("topbar-notifs");
  if(notifBtn)notifBtn.classList.toggle("is-active",target==="notifications");
  renderPageHeader();
}
function syncToggleStates(){
  for(const [inputId,stateId] of [["prompt-caching","prompt-caching-state"],["settings-prompt-caching","settings-prompt-caching-state"],["idle-auto-stop-enabled","idle-auto-stop-state"],["drive-upload","drive-upload-state"],["settings-use-public-api","settings-use-public-api-state"]]){
    const input=$(inputId);
    const stateEl=$(stateId);
    if(!input||!stateEl)continue;
    const on=!!input.checked;
    stateEl.textContent=on?t("stateOn"):t("stateOff");
    stateEl.classList.toggle("is-on",on);
  }
}
function updateThemeToggleLabel(){
  const theme=document.documentElement.dataset.theme||"dark";
  const isDark=theme==="dark";
  const label=$("theme-toggle-label");
  const icon=$("theme-toggle-icon");
  const sw=$("theme-toggle-switch");
  const btn=$("theme-toggle");
  if(label)label.textContent=isDark?t("themeDark"):t("themeLight");
  if(icon)icon.setAttribute("href",isDark?"#i-moon":"#i-sun");
  if(sw)sw.classList.toggle("is-on",isDark);
  if(btn)btn.setAttribute("aria-pressed",String(isDark));
}
function updateLangToggleSegments(lang){
  document.querySelectorAll("#lang-toggle [data-lang-seg]").forEach(seg=>{
    seg.classList.toggle("is-active",seg.dataset.langSeg===lang);
  });
}
function renderLogStreamStatus(){
  const text=streamConnected?t("streamingLive"):t("disconnected");
  for(const [dotId,labelId] of [["log-stream-dot","log-stream-status"],["session-log-stream-dot","session-log-stream-status"]]){
    const dot=$(dotId);
    const el=$(labelId);
    if(dot)dot.classList.toggle("is-on",streamConnected);
    if(el)el.textContent=text;
  }
}
function updateLogCount(){
  const rows=Array.from(document.querySelectorAll("#log-list .log-line"));
  const filterVal=($("log-filter")?.value||"").trim().toLowerCase();
  const visible=filterVal?rows.filter(r=>!r.hidden).length:rows.length;
  const word=visible===1?t("lineWord"):t("linesWord");
  const countEl=$("log-count");
  if(countEl)countEl.textContent=filterVal?`${visible}/${rows.length} ${t("linesWord")}`:`${visible} ${word}`;
  const sessRows=Array.from(document.querySelectorAll("#session-log-list .log-line"));
  const sessCountEl=$("session-log-count");
  if(sessCountEl){
    const sw=sessRows.length===1?t("lineWord"):t("linesWord");
    sessCountEl.textContent=`${sessRows.length} ${sw}`;
  }
}
function applyLogFilter(){
  const q=($("log-filter")?.value||"").trim().toLowerCase();
  document.querySelectorAll("#log-list .log-line").forEach(row=>{
    if(!q){row.hidden=false;return;}
    row.hidden=!row.textContent.toLowerCase().includes(q);
  });
  updateLogCount();
}
function applyLanguage(lang){
  currentLang=lang==="ar"?"ar":"en";
  document.documentElement.lang=currentLang;
  document.documentElement.dir=currentLang==="ar"?"rtl":"ltr";
  document.querySelectorAll("[data-i18n]").forEach(el=>{
    const k=el.dataset.i18n;
    if(translations[currentLang][k])el.textContent=translations[currentLang][k];
  });
  document.querySelectorAll("[data-i18n-placeholder]").forEach(el=>{
    const k=el.dataset.i18nPlaceholder;
    if(translations[currentLang][k])el.setAttribute("placeholder",translations[currentLang][k]);
  });
  updateLangToggleSegments(currentLang);
  const langSel=$("language-select");
  if(langSel)langSel.value=currentLang;
  updateThemeToggleLabel();
  syncToggleStates();
  renderPageHeader();
  renderLogStreamStatus();
  updateLogCount();
  if(lastStateData){
    renderDashboardState(lastStateData);
    renderSessionView(lastStateData);
    renderConnectionView(lastStateData);
    renderPlaygroundState(lastStateData);
    renderSettingsView(lastStateData);
    const cachePill=$("cache-pill");
    if(cachePill){cachePill.textContent=lastStateData.cache?.build_cached?t("cached"):t("notCached");cachePill.className=`status-pill ${lastStateData.cache?.build_cached?"status-running":"status-idle"}`;}
    if(Array.isArray(lastStateData.builds))renderBuilds(lastStateData.builds);
    const connAuthEl=$("connection-auth");
    if(connAuthEl)connAuthEl.textContent=lastStateData.auth?.authenticated?t("authenticated"):t("signedOut");
  }else{
    renderSidebarCards({}, {});
    renderPlaygroundState({});
    renderSettingsView({});
  }
  renderHistory(historyEntries);
  const revealLbl=$("reveal-key-label");
  if(revealLbl)revealLbl.textContent=keyVisible?t("hideKey"):t("revealKey");
  updatePerSlotContext();
  updateGpuFallbackHints();
  updateVramWarning();
  if(lastRecError)renderRecommendationsError(lastRecGpu);
  else if(lastRecPayload)renderRecommendations(lastRecPayload);
  updateGgufHint();
  renderMetricsChart();
  renderLiveSessionTimers();
  renderIdleBanner();
}
function applyTheme(theme){
  const next=theme==="light"?"light":"dark";
  document.documentElement.dataset.theme=next;
  const sel=$("theme-select");
  if(sel)sel.value=next;
  document.querySelectorAll("[data-settings-theme]").forEach(btn=>{
    const on=btn.dataset.settingsTheme===next;
    btn.classList.toggle("active",on);
    btn.setAttribute("aria-pressed",String(on));
  });
  updateThemeToggleLabel();
}
function showTab(name, updateHash=true){
  const target=VALID_TABS.has(name)?name:"dashboard";
  setActiveNav(target);
  document.querySelectorAll("section.page[id^='page-']").forEach(sec=>{
    sec.classList.toggle("active",sec.id===`page-${target}`);
  });
  if(updateHash&&typeof history.replaceState==="function"){
    const desiredHash=`#${target}`;
    if(location.hash!==desiredHash)history.replaceState(null,"",desiredHash);
  }
  if(typeof window.scrollTo==="function")window.scrollTo(0,0);
  if(target==="history")loadHistory();
  if(target==="notifications")loadNotifications();
}
function tabFromHash(){
  const raw=String(location.hash||"").replace(/^#/,"").replace(/^page-/,"").trim().toLowerCase();
  return VALID_TABS.has(raw)?raw:"dashboard";
}
function statusLabel(status){const map={idle:t("ready"),running:t("running"),error:t("error"),stale:t("stale"),provisioning:t("provisioning"),bootstrapping:t("working"),connecting_tunnel:t("connecting"),reconnecting:t("reconnecting"),authenticating:t("working")};return map[status]||status||t("ready");}
function formatTime(value){if(!value)return "—";const d=new Date(value);return Number.isNaN(d.getTime())?"—":d.toLocaleString(currentLang==="ar"?"ar-EG":"en-US",{hour:"2-digit",minute:"2-digit",month:"short",day:"numeric"});}
const STARTING_STATES = new Set(["provisioning", "bootstrapping", "inspecting_gpu", "gpu_ready", "restoring_build", "downloading_build", "building", "selecting_quant", "downloading_model", "starting_server", "saving_build", "connecting_tunnel"]);
function extractQuantLabel(filename){
  const m=String(filename||"").match(/(?:^|[-_.])((?:I?Q\d+(?:_[A-Z0-9]+)*)|(?:BF16|F16|F32|MXFP4|NVFP4))(?=[-_. ]|\.gguf|$)/i);
  return m?m[1].toUpperCase():"";
}
function renderSidebarCards(session, auth){
  const s=session||{};
  const a=auth||{};
  const status=s.status||"idle";
  const running=status==="running";
  const reconnecting=status==="reconnecting";
  const starting=STARTING_STATES.has(status);
  const isError=status==="error"||status==="stale";
  const gpuEl=$("sidebar-gpu-name");
  const gpuMetaEl=$("sidebar-gpu-meta");
  const rtPill=$("sidebar-runtime-pill");
  if(running||reconnecting||starting||isError){
    const vramTotal=Number(s.vram_total_gb||0);
    if(gpuEl)gpuEl.textContent=s.gpu_name||s.gpu||t("startingLabel");
    if(gpuMetaEl){
      if(vramTotal>0)gpuMetaEl.textContent=`Colab · ${Math.round(vramTotal)} GB`;
      else if(s.gpu)gpuMetaEl.textContent=`Colab · ${s.gpu}`;
      else gpuMetaEl.textContent="Colab GPU";
    }
    if(rtPill){
      rtPill.textContent=running?t("connectedLabel"):reconnecting?t("reconnecting"):isError?t("error"):t("startingLabel");
      rtPill.className=`status-pill ${running?"status-running":isError?"status-error":"status-idle"}`;
    }
  }else{
    if(gpuEl)gpuEl.textContent=t("noRuntime");
    if(gpuMetaEl)gpuMetaEl.textContent=t("noActiveSession");
    if(rtPill){rtPill.textContent=t("idleLabel");rtPill.className="status-pill status-idle";}
  }
  const authTitle=$("sidebar-auth-title");
  const authSub=$("sidebar-auth-sub");
  const authDot=$("sidebar-auth-dot");
  const authFoot=$("sidebar-auth-foot");
  if(a.authenticated){
    if(authTitle)authTitle.textContent=t("signedInToColab");
    if(authSub)authSub.textContent=a.email||t("officialColabCli");
    if(authDot)authDot.classList.add("is-on");
  }else{
    if(authTitle)authTitle.textContent=t("notSignedIn");
    if(authSub)authSub.textContent=t("signInColab");
    if(authDot)authDot.classList.remove("is-on");
  }
  if(authFoot)authFoot.textContent=t("localOnly");
}
function recordSpeedSample(session, opts={}){
  const s=session||{};
  const status=s.status||"idle";
  const key=s.session_name||s.started_at||"";
  if(status!=="running"&&status!=="reconnecting"){
    if(lastSampleSessionKey){speedSamples=[];lastSampleSessionKey="";}
    return;
  }
  if(key!==lastSampleSessionKey){
    speedSamples=[];
    lastSampleSessionKey=key;
  }
  const ts=Date.now();
  const speed=Math.max(0,Number(s.generation_speed||0));
  const last=speedSamples[speedSamples.length-1];
  if(opts.force||!last||ts-last.ts>=2000||Math.abs(speed-last.speed)>0.01){
    speedSamples.push({ts,speed});
  }
  const cutoff=ts-LIVE_METRICS_WINDOW_SEC*1000;
  while(speedSamples.length>240||(speedSamples.length>2&&speedSamples[0].ts<cutoff)){
    speedSamples.shift();
  }
}
function renderSpeedSparkline(samples){
  const path=$("speed-sparkline-line");
  if(!path)return;
  if(!samples||samples.length<2){
    path.setAttribute("d","M2 24 L98 24");
    return;
  }
  const vals=samples.slice(-24).map(p=>p.speed);
  const maxV=Math.max(10,...vals)*1.15;
  const pts=vals.map((v,i)=>{
    const x=2+(i/(vals.length-1))*96;
    const y=25-(v/maxV)*21;
    return `${x.toFixed(1)} ${y.toFixed(1)}`;
  });
  path.setAttribute("d",`M${pts.join(" L")}`);
}
function formatWindowTick(secAgo){
  const s=Math.round(secAgo);
  if(s<=0)return currentLang==="ar"?"الآن":"Now";
  if(s>=3600)return `-${Math.round(s/3600)}h`;
  if(s>=60)return `-${Math.round(s/60)}m`;
  return `-${s}s`;
}
function renderMetricsChart(){
  const grid=$("metrics-grid");
  const line=$("metrics-line");
  const area=$("metrics-area");
  const dot=$("metrics-dot");
  const callout=$("metrics-callout");
  const livePill=$("metrics-live-pill");
  const s=currentSessionState||{};
  const running=s.status==="running";
  const currentSpeed=Math.max(0,Number(s.generation_speed||0));
  if(callout)callout.textContent=`${currentSpeed.toFixed(1)} tok/s`;
  if(livePill){
    livePill.textContent=`● ${running?t("liveLabel"):t("idleLabel")}`;
    livePill.className=`status-pill ${running?"status-running":"status-idle"}`;
  }
  const now=Date.now();
  const winMs=LIVE_METRICS_WINDOW_SEC*1000;
  const inWin=speedSamples.filter(p=>p.ts>=now-winMs);
  renderSpeedSparkline(inWin.length?inWin:speedSamples);
  if(!grid||!line||!area||!dot)return;
  const left=44,right=548,top=18,bottom=156,w=right-left,h=bottom-top;
  const maxValRaw=Math.max(currentSpeed,...inWin.map(p=>p.speed),0);
  const yMax=maxValRaw<=0?20:Math.ceil((maxValRaw*1.25)/5)*5;
  const svgNS="http://www.w3.org/2000/svg";
  grid.replaceChildren();
  const steps=4;
  for(let i=0;i<=steps;i++){
    const frac=i/steps;
    const y=bottom-frac*h;
    const gl=document.createElementNS(svgNS,"line");
    gl.setAttribute("x1",String(left));
    gl.setAttribute("x2",String(right));
    gl.setAttribute("y1",y.toFixed(1));
    gl.setAttribute("y2",y.toFixed(1));
    gl.setAttribute("class","chart-grid");
    grid.append(gl);
    const lbl=document.createElementNS(svgNS,"text");
    lbl.setAttribute("x",String(left-8));
    lbl.setAttribute("y",(y+4).toFixed(1));
    lbl.setAttribute("text-anchor","end");
    lbl.setAttribute("class","chart-label");
    lbl.textContent=String(Math.round(frac*yMax));
    grid.append(lbl);
  }
  const tickCount=4;
  for(let i=0;i<=tickCount;i++){
    const frac=i/tickCount;
    const x=left+frac*w;
    const secAgo=LIVE_METRICS_WINDOW_SEC*(1-frac);
    const lbl=document.createElementNS(svgNS,"text");
    lbl.setAttribute("x",x.toFixed(1));
    lbl.setAttribute("y",String(bottom+22));
    lbl.setAttribute("text-anchor",i===tickCount?"end":i===0?"start":"middle");
    lbl.setAttribute("class","chart-label");
    lbl.textContent=formatWindowTick(secAgo);
    grid.append(lbl);
  }
  if(!inWin.length){
    const flatY=currentSpeed>0?bottom-(currentSpeed/yMax)*h:bottom;
    line.setAttribute("d",`M${left} ${flatY.toFixed(1)} L${right} ${flatY.toFixed(1)}`);
    area.setAttribute("d",currentSpeed>0?`M${left} ${flatY.toFixed(1)} L${right} ${flatY.toFixed(1)} L${right} ${bottom} L${left} ${bottom} Z`:"");
    dot.setAttribute("cx",String(right));
    dot.setAttribute("cy",flatY.toFixed(1));
    dot.hidden=!running;
    return;
  }
  const plotted=inWin.length===1?[{ts:now-winMs*0.04,speed:inWin[0].speed},inWin[0]]:inWin;
  const pts=plotted.map(p=>{
    const x=left+Math.max(0,Math.min(1,(p.ts-(now-winMs))/winMs))*w;
    const y=bottom-Math.max(0,Math.min(1,p.speed/yMax))*h;
    return [x,y];
  });
  const lastPt=pts[pts.length-1];
  const dLine=`M${pts.map(([x,y])=>`${x.toFixed(1)} ${y.toFixed(1)}`).join(" L")}`;
  const dArea=`${dLine} L${lastPt[0].toFixed(1)} ${bottom} L${pts[0][0].toFixed(1)} ${bottom} Z`;
  line.setAttribute("d",dLine);
  area.setAttribute("d",dArea);
  dot.setAttribute("cx",lastPt[0].toFixed(1));
  dot.setAttribute("cy",lastPt[1].toFixed(1));
  dot.hidden=!running;
}
function computeStepProgress(status, stepProgress){
  let fallback={provision:0,build:0,model:0,tunnel:0};
  if(status==="provisioning")fallback={provision:50,build:0,model:0,tunnel:0};
  else if(["bootstrapping","inspecting_gpu","gpu_ready"].includes(status))fallback={provision:100,build:0,model:0,tunnel:0};
  else if(["restoring_build","downloading_build","building"].includes(status))fallback={provision:100,build:50,model:0,tunnel:0};
  else if(["selecting_quant","downloading_model"].includes(status))fallback={provision:100,build:100,model:50,tunnel:0};
  else if(["starting_server","saving_build"].includes(status))fallback={provision:100,build:100,model:100,tunnel:0};
  else if(status==="connecting_tunnel"||status==="reconnecting")fallback={provision:100,build:100,model:100,tunnel:50};
  else if(status==="running")fallback={provision:100,build:100,model:100,tunnel:100};
  const sp=(stepProgress&&typeof stepProgress==="object")?stepProgress:fallback;
  return {
    provision:Math.max(0,Math.min(100,Number(sp.provision??fallback.provision??0))),
    build:Math.max(0,Math.min(100,Number(sp.build??fallback.build??0))),
    model:Math.max(0,Math.min(100,Number(sp.model??fallback.model??0))),
    tunnel:Math.max(0,Math.min(100,Number(sp.tunnel??fallback.tunnel??0))),
  };
}
function setDashStep(key, pct, subText){
  const el=document.querySelector(`[data-dash-step="${key}"]`);
  if(!el)return;
  const clamped=Math.max(0,Math.min(100,Math.round(Number(pct||0))));
  el.classList.toggle("done",clamped>=100);
  el.classList.toggle("active",clamped>0&&clamped<100);
  const pctEl=el.querySelector(".dash-step-pct");
  if(pctEl)pctEl.textContent=`${clamped}%`;
  const fill=el.querySelector(".progress-fill");
  if(fill)fill.style.width=`${clamped}%`;
  if(subText!==undefined){
    const sub=el.querySelector("small");
    if(sub)sub.textContent=subText;
  }
}
function updateDashTimeline(data){
  const s=data?.session||{};
  const auth=data?.auth||{};
  const status=s.status||"idle";
  const running=status==="running";
  const overall=Math.max(0,Math.min(100,Math.round(Number(s.progress||0))));
  const sp=computeStepProgress(status,s.step_progress);
  const authPct=auth.authenticated?100:(auth.awaiting_code||auth.status==="authenticating"?50:0);
  const authSub=auth.authenticated?(auth.email||t("signedInColabSub")):(auth.awaiting_code?t("awaitingCodeSub"):t("signInRequired"));
  const vramTotal=Number(s.vram_total_gb||0);
  const chainArr=Array.isArray(s.gpu_chain)?s.gpu_chain:[];
  const downgradedNote=s.gpu_downgraded&&chainArr.length?` (${t("gpuDowngradedBadge")}: ${chainArr[0]} → ${s.gpu||""})`:"";
  const provSub=sp.provision>0?`${s.gpu_name||s.gpu||"GPU"}${vramTotal?` · ${Math.round(vramTotal)} GB`:""}${downgradedNote}`:(chainArr.length?chainArr.join(" → "):t("waitingStartShort"));
  const buildSub=sp.build>=100?`${t("llamaRuntimeSub")} · ${t("ready")}`:t("llamaRuntimeSub");
  const modelSub=status==="downloading_model"&&s.message?s.message:(s.filename?(s.mmproj_filename?`${s.filename} + ${s.mmproj_filename}`:s.filename):(s.repo_id||t("waitingStartShort")));
  const tunnelSub=running?`llama-server · ${t("connectedLabel")}`:t("serverTunnelSub");
  const readyPct=running?100:overall;
  setDashStep("auth",authPct,authSub);
  setDashStep("provision",sp.provision,provSub);
  setDashStep("build",sp.build,buildSub);
  setDashStep("model",sp.model,modelSub);
  setDashStep("tunnel",sp.tunnel,tunnelSub);
  setDashStep("ready",readyPct,running?t("endpointHealthy"):(s.message&&status!=="idle"?s.message:t("waitingStartShort")));
  const readyWrap=$("dash-timeline-ready");
  if(readyWrap)readyWrap.classList.toggle("is-idle",!running&&readyPct===0);
  const readyBadge=$("step-ready-badge");
  if(readyBadge)readyBadge.textContent=running?t("activeBadge"):(status==="error"||status==="stale"?t("error"):t("waitingBadge"));
  const subEl=$("dash-session-sub");
  if(subEl){
    if(s.session_name){
      const started=s.started_at?` · ${t("startedLabel")} ${formatTime(s.started_at)}`:"";
      subEl.textContent=`${t("sessionPrefix")} #${s.session_name}${started}`;
    }else{
      subEl.textContent=t("noActiveColabSession");
    }
  }
}
function renderDashboardState(data){
  const s=data?.session||{};
  const auth=data?.auth||{};
  const status=s.status||"idle";
  const running=status==="running";
  renderSidebarCards(s,auth);
  renderPageHeader();
  const stateEl=$("stat-state");
  if(stateEl)stateEl.textContent=statusLabel(status);
  const gpuEl=$("stat-gpu");
  if(gpuEl)gpuEl.textContent=s.gpu_name||s.gpu||t("noGpu");
  const total=Number(s.vram_total_gb||0),free=Number(s.vram_free_gb||0);
  const used=total>0?Math.max(0,total-free):0;
  const pct=total>0?Math.round((used/total)*100):0;
  const gpuTotalEl=$("stat-gpu-total");
  if(gpuTotalEl)gpuTotalEl.textContent=total>0?`· ${Math.round(total)} GB`:"";
  const vramEl=$("stat-vram");
  if(vramEl)vramEl.textContent=total>0?`VRAM ${used.toFixed(1)} / ${total.toFixed(1)} GB`:"VRAM —";
  const vramPctEl=$("stat-vram-pct");
  if(vramPctEl)vramPctEl.textContent=total>0?`${pct}%`:"";
  const vramBar=$("vram-bar");
  if(vramBar)vramBar.style.width=total>0?`${Math.max(0,Math.min(100,pct))}%`:"0%";
  const gpuDot=$("stat-gpu-dot");
  if(gpuDot)gpuDot.classList.toggle("is-on",running);
  const gpuNameEl=$("stat-gpu-name");
  if(gpuNameEl)gpuNameEl.textContent=running?"Colab GPU":(s.gpu_name||t("waitingSession"));
  const fbBadge=$("stat-gpu-fallback");
  if(fbBadge){
    const chainArr=Array.isArray(s.gpu_chain)?s.gpu_chain:[];
    if(s.gpu_downgraded&&chainArr.length&&s.gpu){
      fbBadge.hidden=false;
      fbBadge.textContent=`${t("gpuDowngradedBadge")}: ${chainArr[0]} → ${s.gpu}`;
      fbBadge.title=s.gpu_fallback_summary||"";
    }else{
      fbBadge.hidden=true;
      fbBadge.textContent="";
      fbBadge.title="";
    }
  }
  const activeModelEl=$("active-model");
  if(activeModelEl){
    activeModelEl.textContent=s.repo_id||t("noModelRunning");
    activeModelEl.title=s.repo_id||"";
  }
  const quant=extractQuantLabel(s.filename);
  const quantEl=$("stat-model-quant");
  if(quantEl){quantEl.hidden=!quant;quantEl.textContent=quant;}
  setVisionBadgeState($("stat-model-vision"),!!s.repo_id&&s.vision===true,s.mmproj_filename?{filename:s.mmproj_filename,size_bytes:s.mmproj_size_bytes}:null);
  const modelFileEl=$("stat-model-file");
  if(modelFileEl){
    modelFileEl.textContent=s.filename?`${s.filename} · llama.cpp`:t("selectModelHint");
    modelFileEl.title=s.filename||"";
  }
  const modelStatusEl=$("stat-model-status");
  if(modelStatusEl){
    if(running)modelStatusEl.textContent=`✓ ${t("loadedAndActive")}`;
    else if(status==="idle")modelStatusEl.textContent=t("waitingSession");
    else modelStatusEl.textContent=s.message||statusLabel(status);
  }
  const ctxValEl=$("stat-context-val");
  const ctxSlotsEl=$("stat-context-slots");
  const slotsBarsEl=$("stat-slots-bars");
  const ctxEl=$("detail-context");
  const ctxMetaEl=$("stat-context-meta");
  const totalCtx=Number(s.context||0);
  const parallelCount=Math.max(1,Number(s.parallel||1));
  const perSlot=Number(s.per_slot_context||(totalCtx?Math.floor(totalCtx/parallelCount):0));
  if(ctxValEl)ctxValEl.textContent=totalCtx>0?totalCtx.toLocaleString():"—";
  if(ctxSlotsEl)ctxSlotsEl.textContent=s.parallel?`× ${parallelCount} ${parallelCount===1?t("slotWord"):t("slotsWord")}`:"";
  if(slotsBarsEl){
    slotsBarsEl.replaceChildren();
    if(s.parallel){
      const count=Math.min(8,parallelCount);
      for(let i=0;i<count;i++){
        const bar=document.createElement("i");
        if(!running)bar.className="is-muted";
        slotsBarsEl.append(bar);
      }
    }
  }
  if(ctxEl){
    if(s.sizing_summary)ctxEl.textContent=s.sizing_summary;
    else if(totalCtx>0)ctxEl.textContent=`${perSlot.toLocaleString()} × ${parallelCount} ${parallelCount===1?t("slotWord"):t("slotsWord")}`;
    else ctxEl.textContent="—";
    ctxEl.title=s.sizing_summary||"";
  }
  if(ctxMetaEl){
    ctxMetaEl.textContent=perSlot>0?`${perSlot.toLocaleString()} ${t("tokensPerSlot")}${s.native_context_capped?` · ${t("nativeContextLimit")}`:""}`:t("dynamicContextSizing");
  }
  const speedEl=$("stat-speed");
  if(speedEl)speedEl.textContent=Number(s.generation_speed||0).toFixed(1);
  const reqEl=$("stat-requests");
  if(reqEl)reqEl.textContent=Number(s.request_count||0).toLocaleString();
  const tokEl=$("stat-tokens");
  if(tokEl)tokEl.textContent=Number(s.token_count||0).toLocaleString();
  const pcFoot=$("stat-prompt-cache");
  if(pcFoot){
    const lastPt=Number(s.last_prompt_tokens||0);
    const lastCt=Number(s.last_cached_tokens||0);
    const cacheReported=!!s.last_cache_reported||lastCt>0;
    if(lastPt>0){
      if(cacheReported){
        const hitPct=Math.round((lastCt/lastPt)*100);
        pcFoot.textContent=`${t("lastPromptLabel")}: ${lastPt.toLocaleString()} ${t("promptShortLabel")} · ${lastCt.toLocaleString()} ${t("cachedShortLabel")} (${hitPct}%)`;
      }else{
        pcFoot.textContent=`${t("lastPromptLabel")}: ${lastPt.toLocaleString()} ${t("promptShortLabel")}`;
      }
    }else{
      pcFoot.textContent=t("avgSpeed");
    }
  }
  const cachedTotalEl=$("stat-cached-total");
  if(cachedTotalEl){
    const totalCached=Number(s.total_cached_tokens||0);
    cachedTotalEl.textContent=totalCached>0?`${totalCached.toLocaleString()} ${t("cachedShortLabel")}`:"";
  }
  const pillClass=`status-pill ${running?"status-running":status==="error"||status==="stale"?"status-error":"status-idle"}`;
  const pill=$("session-pill");
  if(pill){pill.textContent=`● ${running?t("liveLabel"):statusLabel(status)}`;pill.className=pillClass;}
  const sessPill=$("session-status-pill");
  if(sessPill){sessPill.textContent=running?`● ${t("liveLabel")}`:statusLabel(status);sessPill.className=pillClass;}
  const sessMsg=$("session-message-text");
  if(sessMsg)sessMsg.textContent=s.message||statusLabel(status);
  updateDashTimeline(data);
  renderMetricsChart();
}
let activeToolSnippet = "kilo";
function setSessStep(key, pct, subText){
  const el=document.querySelector(`[data-sess-step="${key}"]`);
  if(!el)return;
  const clamped=Math.max(0,Math.min(100,Math.round(Number(pct||0))));
  el.classList.toggle("done",clamped>=100);
  el.classList.toggle("active",clamped>0&&clamped<100);
  const pctEl=el.querySelector(".dash-step-pct");
  if(pctEl)pctEl.textContent=`${clamped}%`;
  const fill=el.querySelector(".progress-fill");
  if(fill)fill.style.width=`${clamped}%`;
  if(subText!==undefined){
    const sub=el.querySelector("small");
    if(sub)sub.textContent=subText;
  }
}
function syncIdleDurationButtons(minutes, enabled){
  const activeMin=String(minutes||30);
  document.querySelectorAll("[data-idle-minutes]").forEach(btn=>{
    const on=btn.dataset.idleMinutes===activeMin;
    btn.classList.toggle("active",on);
    btn.setAttribute("aria-pressed",String(on));
    btn.disabled=!enabled;
  });
}
function renderSessionView(data){
  const s=data?.session||{};
  const auth=data?.auth||{};
  const conn=data?.connection||{};
  const status=s.status||"idle";
  const running=status==="running";
  const reconnecting=status==="reconnecting";
  const starting=STARTING_STATES.has(status);
  const isError=status==="error"||status==="stale";
  const hero=$("session-hero-card");
  if(hero){
    hero.classList.toggle("is-running",running);
    hero.classList.toggle("is-starting",starting||reconnecting);
    hero.classList.toggle("is-error",isError);
  }
  const heroTitle=$("session-hero-title");
  if(heroTitle){
    heroTitle.textContent=running?t("modelServerReady"):reconnecting?t("reconnectingSessionTitle"):starting?t("startingSessionTitle"):isError?t("sessionErrorTitle"):t("noActiveSession");
  }
  const idVal=$("session-id-value");
  const copyIdBtn=$("copy-session-id");
  const sname=s.session_name||"";
  if(idVal)idVal.textContent=sname?`#${sname}`:"—";
  if(copyIdBtn)copyIdBtn.disabled=!sname;
  const sp=computeStepProgress(status,s.step_progress);
  const authPct=auth.authenticated?100:(auth.awaiting_code||auth.status==="authenticating"?50:0);
  const authSub=auth.authenticated?(auth.email||t("signedInColabSub")):(auth.awaiting_code?t("awaitingCodeSub"):t("signInRequired"));
  const vramTotal=Number(s.vram_total_gb||0);
  const chainArr=Array.isArray(s.gpu_chain)?s.gpu_chain:[];
  const downgradedNote=s.gpu_downgraded&&chainArr.length?` (${t("gpuDowngradedBadge")}: ${chainArr[0]} → ${s.gpu||""})`:"";
  const provSub=sp.provision>0?`${s.gpu_name||s.gpu||"GPU"}${vramTotal?` · ${Math.round(vramTotal)} GB VRAM`:""}${downgradedNote}`:(chainArr.length?chainArr.join(" → "):t("waitingStartShort"));
  const buildSub=sp.build>=100?`${t("llamaRuntimeSub")} · ${t("ready")}`:t("llamaRuntimeSub");
  const modelSub=status==="downloading_model"&&s.message?s.message:(s.filename?(s.mmproj_filename?`${s.filename} + ${s.mmproj_filename}`:s.filename):(s.repo_id||t("waitingStartShort")));
  const serverPct=running||["starting_server","saving_build","connecting_tunnel","reconnecting"].includes(status)?100:(sp.model>=100&&starting?50:0);
  const serverSub=running&&s.context?`ctx ${Number(s.context).toLocaleString()} · ${Number(s.parallel||1)} ${Number(s.parallel||1)===1?t("slotWord"):t("slotsWord")}`:"llama-server";
  const tunnelConnected=conn.tunnel_status==="connected";
  const tunnelSub=tunnelConnected?`SSH · ${t("connectedLabel")}`:(conn.tunnel_status==="reconnecting"?t("reconnecting"):t("privateSshSub"));
  setSessStep("auth",authPct,authSub);
  setSessStep("provision",sp.provision,provSub);
  setSessStep("build",sp.build,buildSub);
  setSessStep("model",sp.model,modelSub);
  setSessStep("server",serverPct,serverSub);
  setSessStep("tunnel",sp.tunnel,tunnelSub);
  const readyWrap=$("sess-step-ready");
  const readySub=$("sess-ready-sub");
  const readyPill=$("sess-ready-pill");
  if(readyWrap){
    readyWrap.classList.toggle("is-idle",!running);
    readyWrap.classList.toggle("done",running);
  }
  if(readySub)readySub.textContent=running?t("readyAccepting"):(isError?(s.error||s.message||t("error")):t("waitingStartShort"));
  if(readyPill){
    readyPill.textContent=running?`✓ ${t("ready")}`:(isError?t("error"):(starting?t("working"):t("waitingBadge")));
    readyPill.className=`status-pill ${running?"status-running":isError?"status-error":"status-idle"}`;
  }
  const progBadge=$("session-progress-badge");
  if(progBadge){
    progBadge.textContent=running?t("activeBadge"):(isError?t("error"):(starting?`${Number(s.progress||0)}%`:t("idleLabel")));
    progBadge.className=`status-pill ${running?"status-running":isError?"status-error":"status-idle"}`;
  }
  const rtPill=$("session-runtime-pill");
  if(rtPill){
    rtPill.textContent=tunnelConnected?`● ${t("connectedLabel")}`:(running?t("running"):(isError?t("error"):t("idleLabel")));
    rtPill.className=`status-pill ${tunnelConnected||running?"status-running":isError?"status-error":"status-idle"}`;
  }
  const rtVram=$("session-rt-vram");
  if(rtVram){rtVram.hidden=!(vramTotal>0);rtVram.textContent=vramTotal>0?`${Math.round(vramTotal)} GB`:"";}
  const quant=extractQuantLabel(s.filename);
  const rtQuant=$("session-rt-quant");
  if(rtQuant){rtQuant.hidden=!quant;rtQuant.textContent=quant;}
  setVisionBadgeState($("session-rt-vision"),!!(s.filename||s.repo_id)&&s.vision===true,s.mmproj_filename?{filename:s.mmproj_filename,size_bytes:s.mmproj_size_bytes}:null);
  const rtCtx=$("session-rt-ctx");
  if(rtCtx)rtCtx.textContent=s.context?Number(s.context).toLocaleString():"—";
  const rtSlots=$("session-rt-slots");
  if(rtSlots){
    const p=Number(s.parallel||0);
    rtSlots.hidden=!(p>0);
    rtSlots.textContent=p>0?`× ${p} ${p===1?t("slotWord"):t("slotsWord")}`:"";
  }
  const rtTunnel=$("session-rt-tunnel");
  const rtTunnelDot=$("session-rt-tunnel-dot");
  if(rtTunnel){
    rtTunnel.textContent=tunnelConnected?t("connectedLabel"):(conn.tunnel_status==="reconnecting"?t("reconnecting"):t("disconnected"));
    rtTunnel.classList.toggle("is-on",tunnelConnected);
  }
  if(rtTunnelDot)rtTunnelDot.classList.toggle("is-on",tunnelConnected);
  const pcOn=data?.settings?data.settings.prompt_caching!==false:!!$("prompt-caching")?.checked;
  const sessPc=$("session-prompt-caching");
  const sessPcState=$("session-prompt-cache-state");
  if(sessPc)sessPc.checked=pcOn;
  if(sessPcState){sessPcState.textContent=pcOn?t("stateOn"):t("stateOff");sessPcState.classList.toggle("is-on",pcOn);}
  const idleOn=data?.settings?data.settings.idle_auto_stop_enabled!==false:!!$("idle-auto-stop-enabled")?.checked;
  const idleMin=data?.settings?Number(data.settings.idle_auto_stop_minutes||30):Number($("idle-auto-stop-minutes")?.value||30);
  const sessIdle=$("session-idle-enabled");
  const sessIdleState=$("session-idle-state");
  if(sessIdle)sessIdle.checked=idleOn;
  if(sessIdleState){sessIdleState.textContent=idleOn?t("stateOn"):t("stateOff");sessIdleState.classList.toggle("is-on",idleOn);}
  syncIdleDurationButtons(idleMin,idleOn);
  const downNotice=$("session-downgrade-notice");
  const downText=$("session-downgrade-text");
  if(downNotice&&downText){
    if(s.gpu_downgraded){
      downNotice.hidden=false;
      downText.textContent=s.gpu_fallback_summary||`${chainArr[0]||""} → ${s.gpu||""}`;
    }else{
      downNotice.hidden=true;
      downText.textContent="";
    }
  }
  const traceBox=$("session-gpu-trace");
  const traceChain=$("session-gpu-chain-text");
  const traceChips=$("session-gpu-attempt-chips");
  const attemptsArr=Array.isArray(s.gpu_attempts)?s.gpu_attempts:[];
  if(traceBox&&traceChain&&traceChips){
    if(attemptsArr.length>0||chainArr.length>0){
      traceBox.hidden=false;
      traceChain.textContent=chainArr.length?chainArr.join(" → "):"—";
      traceChips.replaceChildren();
      for(const att of attemptsArr){
        const chip=document.createElement("span");
        const st=String(att?.status||"").toLowerCase();
        const cls=st==="allocated"?"is-allocated":st==="capacity"?"is-capacity":(st==="skipped_fit"||st==="ineligible")?"is-skipped":"is-stopped";
        chip.className=`gpu-attempt-chip ${cls}`;
        chip.textContent=`${att?.tier||"?"}: ${formatGpuAttemptStatus(att)}`;
        if(att?.message)chip.title=String(att.message);
        traceChips.append(chip);
      }
    }else{
      traceBox.hidden=true;
      traceChain.textContent="";
      traceChips.replaceChildren();
    }
  }
}
function getToolSnippetConfig(tool){
  const baseUrl=$("base-url")?.textContent?.trim()||"http://127.0.0.1:8765/v1";
  const modelIdRaw=$("model-id")?.textContent?.trim()||"";
  const modelId=modelIdRaw&&modelIdRaw!=="—"?modelIdRaw:"YOUR_MODEL_ID";
  const keyDisplay=keyVisible&&apiKeyValue?apiKeyValue:"YOUR_LOCALCOLAB_KEY";
  if(tool==="continue"){
    return {
      file:"config.yaml",
      path:"Continue → ~/.continue/config.yaml",
      code:`models:\n  - name: LocalColab\n    provider: openai\n    model: ${modelId}\n    apiBase: ${baseUrl}\n    apiKey: ${keyDisplay}`,
    };
  }
  if(tool==="openwebui"){
    return {
      file:"open-webui-env.txt",
      path:"Open WebUI → Admin Panel → Settings → Connections",
      code:`OPENAI_API_BASE_URL=${baseUrl}\nOPENAI_API_KEY=${keyDisplay}\nDEFAULT_MODELS=${modelId}`,
    };
  }
  return {
    file:"kilo-code-settings.json",
    path:"Kilo Code → Settings → API Provider",
    code:`{\n  "apiProvider": "openai-compatible",\n  "baseUrl": "${baseUrl}",\n  "apiKey": "${keyDisplay}",\n  "model": "${modelId}"\n}`,
  };
}
function renderToolSnippet(tool=activeToolSnippet){
  activeToolSnippet=tool||"kilo";
  document.querySelectorAll(".tool-card[data-tool]").forEach(btn=>{
    const on=btn.dataset.tool===activeToolSnippet;
    btn.classList.toggle("active",on);
    btn.setAttribute("aria-pressed",String(on));
  });
  const cfg=getToolSnippetConfig(activeToolSnippet);
  const fileEl=$("tool-snippet-file");
  const codeEl=$("tool-snippet-code");
  const pathEl=$("tool-snippet-path");
  if(fileEl)fileEl.textContent=cfg.file;
  if(codeEl)codeEl.textContent=cfg.code;
  if(pathEl)pathEl.textContent=cfg.path;
}
function renderConnectionView(data){
  const s=data?.session||{};
  const conn=data?.connection||{};
  const tunnelStatus=conn.tunnel_status||"disconnected";
  const connected=tunnelStatus==="connected";
  const reconnecting=tunnelStatus==="reconnecting";
  const running=s.status==="running";
  const serverPill=$("conn-server-pill");
  if(serverPill){
    serverPill.textContent=running?t("localServerRunning"):t("localOnlyIdle");
    serverPill.className=`status-pill ${running?"status-running":"status-idle"}`;
  }
  const urlDot=$("conn-url-dot");
  if(urlDot)urlDot.classList.toggle("is-on",connected||running);
  const tunnelEl=$("tunnel-status");
  if(tunnelEl)tunnelEl.textContent=connected?t("tunnelConnectedTitle"):reconnecting?t("tunnelReconnectingTitle"):t("tunnelDisconnectedTitle");
  const tunnelDot=$("conn-tunnel-dot");
  if(tunnelDot)tunnelDot.classList.toggle("is-on",connected);
  const tunnelSub=$("conn-tunnel-sub");
  if(tunnelSub){
    let hostPort="127.0.0.1:8765";
    try{hostPort=new URL(conn.base_url||"http://127.0.0.1:8765/v1").host;}catch{}
    tunnelSub.textContent=`${hostPort} · ${t("privateSshSub")}`;
  }
  const latEl=$("conn-latency");
  const prefillMs=Number(s.last_prefill_ms||0);
  if(latEl)latEl.textContent=prefillMs>0?`${Math.round(prefillMs)} ms`:"—";
  const reqEl=$("conn-requests");
  if(reqEl)reqEl.textContent=Number(s.request_count||0).toLocaleString();
  const cacheRateEl=$("conn-cache-rate");
  const cacheBar=$("conn-cache-bar");
  const totalPt=Number(s.total_prompt_tokens||0);
  const totalCt=Number(s.total_cached_tokens||0);
  const lastPt=Number(s.last_prompt_tokens||0);
  const lastCt=Number(s.last_cached_tokens||0);
  let hitPct=null;
  if(totalPt>0&&(totalCt>0||s.last_cache_reported))hitPct=Math.max(0,Math.min(100,Math.round((totalCt/totalPt)*100)));
  else if(lastPt>0&&(lastCt>0||s.last_cache_reported))hitPct=Math.max(0,Math.min(100,Math.round((lastCt/lastPt)*100)));
  if(cacheRateEl)cacheRateEl.textContent=hitPct!==null?`${hitPct}%`:"—";
  if(cacheBar)cacheBar.style.width=hitPct!==null?`${hitPct}%`:"0%";
  renderToolSnippet(activeToolSnippet);
}
function updateState(data){
  lastStateData=data;
  const s=data.session||{};currentSessionState=s;currentAuthState=data.auth||{};const running=s.status==="running";const status=s.status||"idle";
  recordSpeedSample(s);
  renderDashboardState(data);
  renderLiveSessionTimers();
  const detailGpu=$("detail-gpu");if(detailGpu)detailGpu.textContent=s.gpu_name||s.gpu||"—";
  const detailFile=$("detail-file");if(detailFile)detailFile.textContent=s.filename||"—";
  const detailStarted=$("detail-started");if(detailStarted)detailStarted.textContent=formatTime(s.started_at);
  const stopBtn=$("stop-session");if(stopBtn)stopBtn.disabled=!(running||status==="stale"||status==="error"||!!s.session_name);
  const restartBtn=$("quick-restart");if(restartBtn)restartBtn.disabled=!(s.repo_id&&s.filename);
  renderIdleBanner();
  const progPct=$("progress-percent");if(progPct)progPct.textContent=`${Number(s.progress||0)}%`;
  const progFill=$("large-progress-fill");if(progFill)progFill.style.width=`${Number(s.progress||0)}%`;
  const progMsg=$("progress-message");if(progMsg)progMsg.textContent=s.message||t("waitingStart");
  updateTimeline(status,s.progress||0,s.step_progress);
  const tunnelStatusEl=$("tunnel-status");if(tunnelStatusEl)tunnelStatusEl.textContent=data.connection?.tunnel_status||"Disconnected";
  const connAuthEl=$("connection-auth");if(connAuthEl)connAuthEl.textContent=data.auth?.authenticated?t("authenticated"):t("signedOut");
  const authPill=$("auth-pill");if(authPill){authPill.textContent=data.auth?.authenticated?t("authenticated"):t("signedOut");authPill.className=`status-pill ${data.auth?.authenticated?"status-running":"status-idle"}`;}
  renderAuthStorageState(data.auth||{});
  const authStart=$("auth-start");if(authStart)authStart.textContent=data.auth?.authenticated?(currentLang==="ar"?"تجديد تسجيل الدخول":"Refresh Google sign-in"):t("signInColab");
  const authSignout=$("auth-signout");if(authSignout)authSignout.hidden=!data.auth?.authenticated;
  if(data.auth?.authenticated){const ac=$("auth-code");if(ac)ac.value="";setAuthError("");}
  const cachePill=$("cache-pill");if(cachePill){cachePill.textContent=data.cache?.build_cached?t("cached"):t("notCached");cachePill.className=`status-pill ${data.cache?.build_cached?"status-running":"status-idle"}`;}
  if(Array.isArray(data.builds))renderBuilds(data.builds);
  if(data.connection?.api_key)apiKeyValue=data.connection.api_key;
  const baseUrlEl=$("base-url");if(baseUrlEl)baseUrlEl.textContent=data.connection?.base_url||"http://127.0.0.1:8765/v1";
  const modelId=data.connection?.model_id||"";
  const modelIdEl=$("model-id");if(modelIdEl)modelIdEl.textContent=modelId||"—";
  const copyModelBtn=$("copy-model-id");
  if(copyModelBtn)copyModelBtn.disabled=!modelId;
  renderKey();
  if(data.settings){
    $("drive-upload").checked=!!data.settings.upload_build_to_drive;
    $("gpu-selection").value=data.settings.gpu_selection||"AUTO";
    $("context-size").value=data.settings.context_size||"AUTO";
    $("parallel-requests").value=data.settings.parallel_requests||"AUTO";
    const pcEl=$("prompt-caching");
    if(pcEl)pcEl.checked=data.settings.prompt_caching!==false;
    currentUsagePreset=data.settings.usage_preset||"agent";
    renderUsagePreset(currentUsagePreset);
    const autoStopEl=$("idle-auto-stop-enabled");
    const autoStopMinEl=$("idle-auto-stop-minutes");
    const autoStopOn=data.settings.idle_auto_stop_enabled!==false;
    if(autoStopEl)autoStopEl.checked=autoStopOn;
    if(autoStopMinEl){
      autoStopMinEl.value=String(data.settings.idle_auto_stop_minutes||30);
      autoStopMinEl.disabled=!autoStopOn;
    }
    updatePerSlotContext();
    updateGpuFallbackHints(data.settings.gpu_selection||"AUTO");
    updateVramWarning();
    syncToggleStates();
    const activeTierKey=`${data.settings.gpu_selection||"AUTO"}:${s.gpu||""}:${running?"1":"0"}`;
    if(activeTierKey!==lastRecTierKey){
      loadRecommendations(data.settings.gpu_selection||"AUTO",activeTierKey);
    }else{
      syncSelectedRecCard($("repo-id")?.value?.trim()||"");
    }
  }
  renderSessionView(data);
  renderConnectionView(data);
  renderPlaygroundState(data);
  renderSettingsView(data);
  renderHistoryStats(historyEntries);
}
function updateTimeline(status,progress,stepProgress=null){
  const keys=["provision","build","model","tunnel"];
  const sp=computeStepProgress(status,stepProgress);
  document.querySelectorAll(".timeline-item").forEach((el,i)=>{
    const key=el.dataset.step||keys[i];
    const pct=Math.max(0,Math.min(100,Number(sp[key]??0)));
    el.classList.toggle("done",pct>=100);
    el.classList.toggle("active",pct>0&&pct<100);
    const label=el.querySelector("small");
    if(label)label.textContent=`${pct}%`;
  });
}
function renderKey(){$("api-key").textContent=keyVisible?apiKeyValue:"•".repeat(Math.min(28,apiKeyValue.length||24));}
function formatLogLevelTag(level){
  const norm=String(level||"info").toLowerCase();
  if(norm==="warning"||norm==="warn")return "[WARN]";
  if(norm==="error"||norm==="err")return "[ERR]";
  if(norm==="success"||norm==="ok")return "[OK]";
  return "[INFO]";
}
function appendLog(message,level="info",time=new Date()){
  const norm=String(level||"info").toLowerCase();
  const d=new Date(time);
  const tsText=`[${Number.isNaN(d.getTime())?"--:--:--":d.toLocaleTimeString([],{hour:"2-digit",minute:"2-digit",second:"2-digit",hour12:false})}]`;
  const lvlText=formatLogLevelTag(norm);
  const msgText=String(message).slice(0,450);
  const buildRow=()=>{
    const row=document.createElement("div");
    row.className=`log-line ${norm}`;
    const ts=document.createElement("span");
    ts.className="log-time";
    ts.textContent=tsText;
    const lvl=document.createElement("span");
    lvl.className="log-level";
    lvl.textContent=lvlText;
    const msg=document.createElement("span");
    msg.className="log-message";
    msg.textContent=msgText;
    row.append(ts,lvl,msg);
    return row;
  };
  const list=$("log-list");
  if(list){
    const empty=list.querySelector(".empty-state");
    if(empty)empty.remove();
    const row=buildRow();
    const filterVal=($("log-filter")?.value||"").trim().toLowerCase();
    if(filterVal&&!row.textContent.toLowerCase().includes(filterVal))row.hidden=true;
    list.append(row);
    while(list.children.length>150)list.firstElementChild.remove();
    const autoScrollEl=$("log-autoscroll");
    if(!autoScrollEl||autoScrollEl.checked)list.scrollTop=list.scrollHeight;
  }
  const sessList=$("session-log-list");
  if(sessList){
    const empty=sessList.querySelector(".empty-state");
    if(empty)empty.remove();
    sessList.append(buildRow());
    while(sessList.children.length>150)sessList.firstElementChild.remove();
    const autoScrollEl=$("session-log-autoscroll");
    if(!autoScrollEl||autoScrollEl.checked)sessList.scrollTop=sessList.scrollHeight;
  }
  updateLogCount();
}
function setAuthError(message=""){
  for(const id of ["auth-error","settings-auth-error"]){
    const el=$(id);
    if(!el)continue;
    el.hidden=!message;
    el.textContent=message;
  }
}
function openAuthUrlOnce(url){
  if(!isValidGoogleAuthUrl(url)||url===lastOpenedAuthUrl)return;
  lastOpenedAuthUrl=url;
  window.open(url,"_blank","noopener,noreferrer");
}
function renderCliVersionNotice(auth){
  const hasErr=!!auth?.cli_version_error;
  const isV1=!!auth?.cli_v1_detected;
  const show=hasErr||isV1;
  const steps=Array.isArray(auth?.cli_migration_steps)?auth.cli_migration_steps:[];
  const needsConfirm=isV1&&(!auth?.cli_v1_migration_enabled||!!auth?.cli_v1_reauth_required);
  const canDisable=!!auth?.cli_v1_migration_enabled;
  const msgText=hasErr?String(auth.cli_version_error):(isV1?(needsConfirm?"google-colab-cli 1.0.0+ detected. Complete the manual steps below before using LocalColab.":"google-colab-cli 1.0.0+ migration mode is enabled. LocalColab never runs auth/init commands silently or captures codes/tokens."):"");
  for(const [boxId,titleId,txtId,stepsId,confirmId,disableId] of [
    ["auth-cli-version-notice","auth-cli-version-notice-title","auth-cli-version-notice-text","auth-cli-version-notice-steps","auth-v1-confirm","auth-v1-disable"],
    ["settings-cli-version-notice","settings-cli-version-notice-title","settings-cli-version-notice-text","settings-cli-version-notice-steps","settings-v1-confirm","settings-v1-disable"],
  ]){
    const box=$(boxId);if(box)box.hidden=!show;
    const titleEl=$(titleId);if(titleEl)titleEl.textContent=isV1?t("cliV1MigrationTitle"):t("cliVersionNoticeTitle");
    const txt=$(txtId);if(txt)txt.textContent=msgText;
    const stepsEl=$(stepsId);
    if(stepsEl){
      stepsEl.textContent="";
      const showSteps=show&&isV1&&steps.length>0;
      stepsEl.hidden=!showSteps;
      if(showSteps){
        for(const s of steps){
          const li=document.createElement("li");
          li.textContent=String(s);
          stepsEl.append(li);
        }
      }
    }
    const cBtn=$(confirmId);if(cBtn)cBtn.hidden=!needsConfirm;
    const dBtn=$(disableId);if(dBtn)dBtn.hidden=!canDisable;
  }
}
function renderAuthStorageState(auth){
  const err=auth?.storage_error||"";
  const cliBlocked=!!auth?.cli_version_error||!!auth?.cli_v1_detected;
  for(const [boxId,txtId,btnId] of [["auth-storage-error","auth-storage-error-text","auth-start"],["settings-auth-storage-error","settings-auth-storage-error-text","settings-auth-start"]]){
    const box=$(boxId);if(box)box.hidden=!err;
    const txt=$(txtId);if(txt)txt.textContent=err;
    const btn=$(btnId);if(btn)btn.disabled=auth?.storage_writable===false||cliBlocked;
  }
  renderCliVersionNotice(auth||{});
}
function showAuthControls(data){
  const waiting=!!data.awaiting_code||data.status==="awaiting_code";
  const hasCode=!!($("auth-code")?.value||"").trim()||!!($("settings-auth-code")?.value||"").trim();
  const showCode=waiting||(data.status==="error"&&hasCode);
  const codeRow=$("auth-code-row");if(codeRow)codeRow.hidden=!showCode;
  const codeLbl=$("auth-code-label");if(codeLbl)codeLbl.hidden=!showCode;
  const sWrap=$("settings-auth-code-wrap");if(sWrap)sWrap.hidden=!showCode;
  if(data.status==="error"&&(data.error||data.message)){
    setAuthError(data.error||data.message);
  }else if(data.status==="authenticated"||data.authenticated){
    setAuthError("");
  }else if(data.status==="signed_out"){
    const ac=$("auth-code");if(ac)ac.value="";
    const sac=$("settings-auth-code");if(sac)sac.value="";
    lastAutoSubmittedCode="";
    setAuthError("");
  }
  if("storage_error" in data||"storage_writable" in data)renderAuthStorageState(data);
}
async function ensureApiKey(){
  if(apiKeyValue)return apiKeyValue;
  const d=await api("/api/key/reveal",{method:"POST"});
  apiKeyValue=d.api_key||"";
  return apiKeyValue;
}
async function refreshState(){if(uiLocked)return;try{const data=await api("/api/state");updateState(data);showAuthControls(data.auth||{});}catch(e){if(!uiLocked)appendLog(e.message,"warning");}}
function formatMb(bytes){const n=Number(bytes||0);return n>0?`${(n/(1024*1024)).toFixed(1)} MB`:"0 MB";}
function renderBuilds(builds){
  for(const item of builds||[]){
    const card=document.querySelector(`[data-build-card="${item.tier}"]`);
    if(!card)continue;
    const pill=card.querySelector(".build-pill");
    const btn=card.querySelector(`[data-build-tier="${item.tier}"]`);
    const sizeEl=card.querySelector(".build-size");
    const progWrap=card.querySelector(".build-progress");
    const progFill=progWrap.querySelector(".progress-fill");
    const errEl=card.querySelector(".build-error");
    const downloaded=!!item.downloaded&&!!item.verified;
    const downloading=!!item.downloading;
    pill.textContent=downloading?`${Number(item.progress||0)}%`:downloaded?t("buildDownloaded"):t("buildNotDownloaded");
    pill.className=`status-pill build-pill ${downloading?"status-idle":downloaded?"status-running":item.error?"status-error":"status-idle"}`;
    const actual=formatMb(item.size_bytes);
    const expected=formatMb(item.expected_size_bytes);
    sizeEl.textContent=`${actual} / ${expected} · ${item.arch||""}`;
    progWrap.hidden=!downloading;
    progFill.style.width=`${Math.max(0,Math.min(100,Number(item.progress||0)))}%`;
    errEl.hidden=!item.error;
    errEl.textContent=item.error||"";
    btn.disabled=downloading;
    btn.textContent=downloading?t("downloadingBuild"):downloaded?t("redownloadBuild"):t("downloadBuild");
  }
}
async function downloadBuild(tier){
  const btn=document.querySelector(`[data-build-tier="${tier}"]`);
  if(btn){btn.disabled=true;btn.textContent=t("downloadingBuild");}
  try{
    await api(`/api/builds/${encodeURIComponent(tier)}/download`,{method:"POST"});
    notify(`GPU ${tier} build ready`,"success");
    await refreshState();
  }catch(e){
    appendLog(e.message,"error");
    notify(e.message,"error");
    await refreshState();
  }
}
function formatShortDuration(sec){
  const total=Math.max(0,Math.floor(Number(sec||0)));
  if(total<60)return `${total}s`;
  const h=Math.floor(total/3600);
  const m=Math.floor((total%3600)/60);
  if(h>0)return `${h}h ${m}m`;
  return `${m}m`;
}
function historyEntryDurationSec(item){
  const startMs=Date.parse(item?.started_at||"");
  if(Number.isNaN(startMs))return null;
  if(item?.ended_at){
    const endMs=Date.parse(item.ended_at);
    if(!Number.isNaN(endMs)&&endMs>=startMs)return Math.floor((endMs-startMs)/1000);
  }
  const st=String(item?.final_status||"").toLowerCase();
  const s=currentSessionState||{};
  if(st==="running"&&s.status==="running"&&item?.session_name&&item.session_name===s.session_name){
    return Math.max(0,Math.floor((Date.now()-startMs)/1000));
  }
  return null;
}
function formatCompactCount(num){
  const n=Math.max(0,Number(num||0));
  if(n>=1_000_000)return `${(n/1_000_000).toFixed(2)}M`;
  if(n>=10_000)return `${(n/1_000).toFixed(1)}K`;
  return Math.round(n).toLocaleString();
}
function formatRelativeDay(iso){
  const d=new Date(iso||"");
  if(Number.isNaN(d.getTime()))return "—";
  const now=new Date();
  const todayKey=now.toDateString();
  const yday=new Date(now.getTime()-86400000).toDateString();
  if(d.toDateString()===todayKey)return t("histToday");
  if(d.toDateString()===yday)return t("histYesterday");
  return d.toLocaleDateString(currentLang==="ar"?"ar-EG":"en-US",{month:"short",day:"numeric"});
}
function renderHistoryStats(items){
  const list=Array.isArray(items)?items:[];
  const sessEl=$("hist-stat-sessions");
  const sessSub=$("hist-stat-sessions-sub");
  const gpuTimeEl=$("hist-stat-gpu-time");
  const gpuTimeSub=$("hist-stat-gpu-time-sub");
  const unitsEl=$("hist-stat-units");
  const tokEl=$("hist-stat-tokens");
  if(sessEl)sessEl.textContent=String(list.length);
  const weekCutoff=Date.now()-7*86400*1000;
  const recentCount=list.filter(it=>{const ms=Date.parse(it?.started_at||"");return !Number.isNaN(ms)&&ms>=weekCutoff;}).length;
  if(sessSub)sessSub.textContent=`${recentCount} ${t("histThisWeekSuffix")}`;
  let totalSec=0;
  let timedCount=0;
  let cuLo=0;
  let cuHi=0;
  let hasCu=false;
  for(const item of list){
    const dur=historyEntryDurationSec(item);
    if(dur!==null){
      totalSec+=dur;
      timedCount+=1;
      const tier=resolveClientGpuTier(item.gpu_allocated,item.gpu_name)||resolveClientGpuTier(item.gpu_selection,"");
      if(tier&&GPU_CU_RANGES[tier]){
        const hrs=dur/3600;
        cuLo+=hrs*GPU_CU_RANGES[tier][0];
        cuHi+=hrs*GPU_CU_RANGES[tier][1];
        hasCu=true;
      }
    }
  }
  if(gpuTimeEl){
    if(timedCount>0){
      const hrs=totalSec/3600;
      gpuTimeEl.textContent=hrs>=1?`${hrs.toFixed(1)} h`:formatShortDuration(totalSec);
    }else gpuTimeEl.textContent="—";
  }
  if(gpuTimeSub)gpuTimeSub.textContent=timedCount>0?`${timedCount} ${t("histTimedSessionsWord")}`:t("histNoTimedSessions");
  if(unitsEl)unitsEl.textContent=hasCu?`~${cuLo.toFixed(1)}–${cuHi.toFixed(1)} CU`:"—";
  const activeTokens=Number(currentSessionState?.token_count||0);
  if(tokEl)tokEl.textContent=formatCompactCount(activeTokens);
}
function normalizeHistoryStatus(raw){
  const st=String(raw||"idle").toLowerCase();
  if(st==="running"||st==="reconnecting")return "running";
  if(st==="error"||st==="failed")return "error";
  if(st==="stale"||st==="expired")return "stale";
  if(st==="stopped"||st==="idle"||st==="completed")return "stopped";
  return st;
}
function historyStatusLabel(norm){
  if(norm==="running")return t("running");
  if(norm==="error")return t("error");
  if(norm==="stale")return t("histStatusExpired");
  return t("histStatusStopped");
}
function renderHistory(items){
  historyEntries=Array.isArray(items)?items:[];
  renderHistoryStats(historyEntries);
  const list=$("history-list");
  if(!list)return;
  list.replaceChildren();
  const q=historySearch.trim().toLowerCase();
  const filtered=historyEntries.filter(item=>{
    const normSt=normalizeHistoryStatus(item.final_status);
    if(historyStatusFilter!=="all"&&normSt!==historyStatusFilter)return false;
    if(!q)return true;
    const hay=[item.repo_id,item.filename,item.quantization,item.gpu_allocated,item.gpu_name,item.gpu_selection,item.session_name,item.final_status,item.error].filter(Boolean).join(" ").toLowerCase();
    return hay.includes(q);
  });
  filtered.sort((a,b)=>{
    const ma=Date.parse(a?.started_at||"")||0;
    const mb=Date.parse(b?.started_at||"")||0;
    return historySortDesc?(mb-ma):(ma-mb);
  });
  const totalFiltered=filtered.length;
  const totalPages=Math.max(1,Math.ceil(totalFiltered/HISTORY_PAGE_SIZE));
  if(historyPage>totalPages)historyPage=totalPages;
  if(historyPage<1)historyPage=1;
  const startIdx=(historyPage-1)*HISTORY_PAGE_SIZE;
  const pageItems=filtered.slice(startIdx,startIdx+HISTORY_PAGE_SIZE);
  const showingEl=$("history-showing-text");
  if(showingEl){
    showingEl.textContent=currentLang==="ar"
      ?`عرض ${pageItems.length} من ${totalFiltered} جلسة`
      :`Showing ${pageItems.length} of ${totalFiltered} sessions`;
  }
  const pagEl=$("history-pagination");
  const pagInfo=$("history-page-info");
  const prevBtn=$("history-prev-page");
  const nextBtn=$("history-next-page");
  if(pagEl)pagEl.hidden=totalPages<=1;
  if(pagInfo)pagInfo.textContent=`${historyPage} / ${totalPages}`;
  if(prevBtn)prevBtn.disabled=historyPage<=1;
  if(nextBtn)nextBtn.disabled=historyPage>=totalPages;
  if(!pageItems.length){
    const empty=document.createElement("div");
    empty.className="history-empty-row";
    const icoWrap=document.createElement("span");
    icoWrap.className="hist-empty-ico";
    icoWrap.append(makeSvgIcon("#i-history"));
    const p=document.createElement("p");
    p.textContent=historyEntries.length?t("histNoMatches"):t("noHistory");
    empty.append(icoWrap,p);
    list.append(empty);
    return;
  }
  const activeSession=currentSessionState||{};
  for(const item of pageItems){
    const normSt=normalizeHistoryStatus(item.final_status);
    const isRunning=normSt==="running";
    const matchesLive=isRunning&&activeSession.status==="running"&&(!item.session_name||item.session_name===activeSession.session_name);
    const row=document.createElement("div");
    row.className=`history-row${isRunning?" is-running":""}`;
    row.dataset.historyId=item.id||"";

    // Date cell
    const dateCell=document.createElement("div");
    dateCell.className="hist-date-cell";
    dateCell.append(makeSvgIcon("#i-calendar"));
    const dateText=document.createElement("div");
    const dateB=document.createElement("b");
    dateB.className="ltr-val";
    dateB.textContent=formatTime(item.started_at);
    const dateSm=document.createElement("small");
    dateSm.textContent=formatRelativeDay(item.started_at);
    dateText.append(dateB,dateSm);
    dateCell.append(dateText);

    // Model cell
    const modelCell=document.createElement("div");
    modelCell.className="hist-model-cell";
    const shortName=String(item.repo_id||"—").split("/").pop().replace(/-GGUF$/i,"");
    const badge=document.createElement("span");
    badge.className=`model-badge ${familyBadgeClass(shortName)}`;
    badge.textContent=deriveBadgeText({name:shortName});
    const mInfo=document.createElement("div");
    mInfo.className="hist-model-info";
    const mTitleRow=document.createElement("div");
    mTitleRow.className="hist-model-title-row";
    const mTitle=document.createElement("b");
    mTitle.className="ltr-val";
    mTitle.textContent=shortName;
    mTitle.title=item.repo_id||"";
    mTitleRow.append(mTitle);
    if(item.vision===true)mTitleRow.append(makeVisionBadge());
    const mSub=document.createElement("small");
    mSub.className="ltr-val";
    mSub.textContent=item.quantization||extractQuantLabel(item.filename)||"—";
    mInfo.append(mTitleRow,mSub);
    modelCell.append(badge,mInfo);

    // GPU cell
    const gpuCell=document.createElement("span");
    const finalGpu=item.gpu_allocated||item.gpu_selection||"AUTO";
    const isDowngraded=item.gpu_downgraded===true;
    gpuCell.className=`hist-gpu-chip ltr-val${isDowngraded?" is-downgraded":""}`;
    const histChain=Array.isArray(item.gpu_chain)?item.gpu_chain:[];
    if(isDowngraded&&histChain.length&&item.gpu_allocated){
      gpuCell.textContent=`${item.gpu_allocated} ↓`;
      gpuCell.title=item.gpu_fallback_summary||`${histChain[0]} → ${item.gpu_allocated}`;
    }else{
      gpuCell.textContent=finalGpu;
      if(item.gpu_fallback_summary)gpuCell.title=item.gpu_fallback_summary;
    }

    // Duration cell
    const durSec=historyEntryDurationSec(item);
    const durCell=document.createElement("span");
    durCell.className="hist-num-cell ltr-val";
    durCell.textContent=durSec!==null?formatShortDuration(durSec):"—";

    // Requests cell (real live counter when matching running session, else honest "—")
    const reqCell=document.createElement("span");
    reqCell.className="hist-num-cell ltr-val";
    reqCell.textContent=matchesLive?Number(activeSession.request_count||0).toLocaleString():(item.request_count!=null?Number(item.request_count).toLocaleString():"—");

    // Status cell
    const stPill=document.createElement("span");
    stPill.className=`hist-status-pill hist-status-${normSt}`;
    const dot=document.createElement("i");
    dot.className="dot";
    dot.setAttribute("aria-hidden","true");
    stPill.append(dot,document.createTextNode(historyStatusLabel(normSt)));

    // Actions cell (every button word-labeled EN/AR)
    const actions=document.createElement("div");
    actions.className="hist-actions";
    if(isRunning){
      const logsBtn=document.createElement("button");
      logsBtn.type="button";
      logsBtn.className="button button-secondary btn-xs";
      logsBtn.textContent=t("histViewLogs");
      logsBtn.onclick=()=>{showTab("session");$("session-log-list")?.scrollIntoView({behavior:"smooth",block:"nearest"});};
      const stopBtn=document.createElement("button");
      stopBtn.type="button";
      stopBtn.className="button button-danger btn-xs";
      stopBtn.dataset.deleteId=item.id;
      stopBtn.append(makeSvgIcon("#i-stop"),document.createTextNode(t("stop")));
      stopBtn.onclick=()=>matchesLive?stopSession():deleteHistory(item.id);
      actions.append(logsBtn,stopBtn);
    }else if(normSt==="stale"||normSt==="error"){
      if(item.repo_id&&item.filename){
        const rerun=document.createElement("button");
        rerun.type="button";
        rerun.className="button button-secondary btn-xs";
        rerun.dataset.rerunId=item.id;
        rerun.textContent=t("runAgain");
        rerun.onclick=()=>rerunHistory(item.id);
        actions.append(rerun);
      }
      const rem=document.createElement("button");
      rem.type="button";
      rem.className="button button-secondary btn-xs";
      rem.dataset.deleteId=item.id;
      rem.append(makeSvgIcon("#i-trash"),document.createTextNode(t("histRemoveRecord")));
      rem.onclick=()=>deleteHistory(item.id);
      actions.append(rem);
    }else{
      const logsBtn=document.createElement("button");
      logsBtn.type="button";
      logsBtn.className="button button-secondary btn-xs";
      logsBtn.textContent=t("histViewLogs");
      logsBtn.onclick=()=>{showTab("session");$("session-log-list")?.scrollIntoView({behavior:"smooth",block:"nearest"});};
      const rerun=document.createElement("button");
      rerun.type="button";
      rerun.className="button button-secondary btn-xs";
      rerun.dataset.rerunId=item.id;
      rerun.textContent=t("runAgain");
      rerun.onclick=()=>rerunHistory(item.id);
      const del=document.createElement("button");
      del.type="button";
      del.className="button button-danger btn-xs";
      del.dataset.deleteId=item.id;
      del.append(makeSvgIcon("#i-trash"),document.createTextNode(t("histDelete")));
      del.onclick=()=>deleteHistory(item.id);
      actions.append(logsBtn,rerun,del);
    }

    row.append(dateCell,modelCell,gpuCell,durCell,reqCell,stPill,actions);
    const histAttempts=Array.isArray(item.gpu_attempts)?item.gpu_attempts:[];
    if(item.gpu_fallback_summary||histAttempts.length>0){
      const chainRow=document.createElement("p");
      chainRow.className=`hist-chain-row${isDowngraded?" is-downgraded":""}`;
      chainRow.textContent=item.gpu_fallback_summary||`${t("gpuChainLabel")}: ${histChain.join(" → ")} · ${histAttempts.map(a=>`${a.tier}: ${formatGpuAttemptStatus(a)}`).join(" · ")}`;
      row.append(chainRow);
    }
    if(item.error){
      const err=document.createElement("p");
      err.className="hist-err-row";
      err.textContent=item.error;
      row.append(err);
    }
    list.append(row);
  }
}
function renderSettingsView(data){
  const auth=(data&&data.auth)?data.auth:(currentAuthState||{});
  const settings=(data&&data.settings)?data.settings:(lastStateData?.settings||{});
  const cache=(data&&data.cache)?data.cache:(lastStateData?.cache||{});
  const authed=!!auth.authenticated;
  const dot=$("settings-auth-dot");if(dot)dot.classList.toggle("is-on",authed);
  const titleEl=$("settings-auth-title");if(titleEl)titleEl.textContent=authed?t("signedInToColab"):t("notSignedIn");
  const subEl=$("settings-auth-sub");
  if(subEl){
    if(authed&&auth.email)subEl.textContent=`${t("connectedAsPrefix")} ${auth.email}`;
    else if(authed)subEl.textContent=t("authenticated");
    else subEl.textContent=t("authSubtitle");
  }
  const startLbl=$("settings-auth-start-label");
  if(startLbl)startLbl.textContent=authed?t("refreshSignIn"):t("signInColab");
  const signoutBtn=$("settings-auth-signout");if(signoutBtn)signoutBtn.hidden=!authed;
  const curTheme=document.documentElement.dataset.theme||settings.theme||"dark";
  document.querySelectorAll("[data-settings-theme]").forEach(btn=>{
    const on=btn.dataset.settingsTheme===curTheme;
    btn.classList.toggle("active",on);
    btn.setAttribute("aria-pressed",String(on));
  });
  document.querySelectorAll("[data-settings-lang]").forEach(btn=>{
    const on=btn.dataset.settingsLang===currentLang;
    btn.classList.toggle("active",on);
    btn.setAttribute("aria-pressed",String(on));
  });
  const gpuSel=$("settings-gpu-selection");if(gpuSel)gpuSel.value=settings.gpu_selection||$("gpu-selection")?.value||"AUTO";
  const ctxSel=$("settings-context-size");if(ctxSel)ctxSel.value=settings.context_size||$("context-size")?.value||"AUTO";
  const parSel=$("settings-parallel-requests");if(parSel)parSel.value=settings.parallel_requests||$("parallel-requests")?.value||"AUTO";
  const pcEl=$("settings-prompt-caching");if(pcEl)pcEl.checked=settings.prompt_caching!==false;
  const pubApiOn=!!settings.use_colab_public_api;
  const pubApiEl=$("settings-use-public-api");if(pubApiEl)pubApiEl.checked=pubApiOn;
  const quotaEl=$("settings-gcp-quota-project");
  if(quotaEl&&document.activeElement!==quotaEl)quotaEl.value=settings.gcp_quota_project||"";
  const scopeWarn=$("settings-public-api-scope-warn");
  if(scopeWarn)scopeWarn.hidden=!(pubApiOn&&auth.has_colaboratory_scope===false);
  const pubGuide=$("settings-public-api-guide");
  if(pubGuide)pubGuide.classList.toggle("is-active",pubApiOn);
  const cacheSizeEl=$("settings-cache-size");if(cacheSizeEl)cacheSizeEl.textContent=formatMb(cache.build_cache_bytes||0);
  syncToggleStates();
}
async function loadHistory(){
  try{
    const data=await api("/api/history");
    renderHistory(data.items||[]);
  }catch(e){
    appendLog(e.message,"warning");
    notify(e.message,"error");
  }
}
async function rerunHistory(id){
  try{
    await api(`/api/history/${encodeURIComponent(id)}/rerun`,{method:"POST"});
    notify(t("rerunStarted"),"info");
    await refreshState();
    showTab("model");
  }catch(e){
    appendLog(e.message,"error");
    notify(e.message,"error");
  }
}
async function deleteHistory(id){
  if(!confirm(t("terminateConfirm")))return;
  try{
    await api(`/api/history/${encodeURIComponent(id)}`,{method:"DELETE"});
    notify(t("historyDeleted"),"success");
    await Promise.all([loadHistory(),refreshState()]);
  }catch(e){
    appendLog(e.message,"error");
    notify(e.message,"error");
  }
}
function applyMetricsEvent(e){
  if(!lastStateData||!lastStateData.session){
    refreshState();
    return;
  }
  const s=lastStateData.session;
  const fields=[
    "request_count","token_count","generation_speed",
    "total_prompt_tokens","total_completion_tokens","total_cached_tokens",
    "last_prompt_tokens","last_cached_tokens","last_completion_tokens","last_prefill_ms",
    "last_cache_reported","last_metrics_source",
    "gpu_name","vram_total_gb","vram_free_gb","last_activity",
    "context","parallel","per_slot_context","sizing_summary",
    "native_context","native_context_capped",
  ];
  for(const k of fields){
    if(e[k]!==undefined&&e[k]!==null)s[k]=e[k];
  }
  currentSessionState=s;
  recordSpeedSample(s,{force:true});
  renderDashboardState(lastStateData);
  renderConnectionView(lastStateData);
  renderLiveSessionTimers();
}
function connectEvents(){
  if(uiLocked)return;
  if(socket&&socket.readyState<=1)return;
  const protocol=location.protocol==="https:"?"wss":"ws";
  socket=new WebSocket(`${protocol}://${location.host}/api/events`);
  socket.onopen=()=>{streamConnected=true;renderLogStreamStatus();if(hadSocketDisconnect){hadSocketDisconnect=false;refreshState();}};
  socket.onerror=()=>{streamConnected=false;renderLogStreamStatus();};
  socket.onmessage=(event)=>{let e;try{e=JSON.parse(event.data);}catch{return;}if(e.type==="log")appendLog(e.message,e.level||"info",e.time);else if(e.type==="metrics"){applyMetricsEvent(e);}else if(e.type==="notification"){const n=e.notification;if(n&&n.id&&!seenNotifIds.has(n.id)){seenNotifIds.add(n.id);notify(n.message,n.level||"info",{persist:false});loadNotifications();}}else if(e.type==="build"){if(e.message)appendLog(e.message,e.status==="error"?"error":"info",e.time);if(e.tier){const card=document.querySelector(`[data-build-card="${e.tier}"]`);if(card){const progWrap=card.querySelector(".build-progress");const progFill=progWrap?.querySelector(".progress-fill");if(progWrap&&progFill){progWrap.hidden=e.status!=="downloading";progFill.style.width=`${Math.max(0,Math.min(100,Number(e.progress||0)))}%`;}}}refreshState();}else if(e.type==="session"||e.type==="auth"||e.type==="tunnel"||e.type==="idle_warning"||e.type==="idle_auto_stop"){if(e.message)appendLog(e.message,e.status==="error"||e.status==="stop_failed"?"error":e.status==="warning"||e.status==="countdown"||e.status==="stopping"?"warning":"info",e.time);if(e.type==="auth"){showAuthControls({status:e.status,auth_url:e.auth_url,error:e.error,message:e.message,awaiting_code:e.status==="awaiting_code"});if(e.auth_url)openAuthUrlOnce(e.auth_url);if(e.status==="authenticated"||e.status==="signed_out"){$("auth-code").value="";lastAutoSubmittedCode="";setAuthError("");}}refreshState();}};
  socket.onclose=(ev)=>{streamConnected=false;hadSocketDisconnect=true;renderLogStreamStatus();if(ev.code===1008)return;setTimeout(connectEvents,3000);};
}
const CONTEXT_TOKENS_MAP = {"16k":16384,"32k":32768,"64k":65536,"128k":131072,"256k":262144,"500k":500000};
function updatePerSlotContext(){
  const el=$("per-slot-context");
  if(!el)return;
  const ctxVal=$("context-size")?.value||"AUTO";
  const parVal=$("parallel-requests")?.value||"AUTO";
  const ctxTokens=CONTEXT_TOKENS_MAP[ctxVal]||0;
  const parNum=["1","2","4"].includes(parVal)?Number(parVal):0;
  let msg="";
  let warn=false;
  if(ctxTokens&&parNum){
    const perSlot=Math.floor(ctxTokens/parNum);
    warn=perSlot<32768;
    msg=currentLang==="ar"
      ?`السياق لكل قناة (slot): ${perSlot.toLocaleString()} توكن (${ctxTokens.toLocaleString()} ÷ ${parNum})`
      :`Per-slot context: ${perSlot.toLocaleString()} tokens (${ctxTokens.toLocaleString()} ÷ ${parNum})`;
    if(warn){
      msg+=currentLang==="ar"?" — قد يكون غير كافٍ لأدوات الوكيل (الموصى به ≥32,768)":" — may be tight for agent tools (≥32,768 recommended)";
    }
  }else if(ctxTokens&&!parNum){
    const autoSlots=ctxTokens>=262144?4:ctxTokens>=131072?2:1;
    const perSlot=Math.floor(ctxTokens/autoSlots);
    msg=currentLang==="ar"
      ?`السياق لكل قناة: AUTO يختار ${autoSlots} قناة (${perSlot.toLocaleString()} توكن/قناة من ${ctxTokens.toLocaleString()})`
      :`Per-slot context: AUTO selects ${autoSlots} slot(s) (${perSlot.toLocaleString()} tokens/slot from ${ctxTokens.toLocaleString()})`;
  }else if(!ctxTokens&&parNum){
    msg=currentLang==="ar"
      ?`السياق لكل قناة: AUTO يحسب السياق الديناميكي من النموذج وVRAM ÷ ${parNum} قناة`
      :`Per-slot context: AUTO sizes total context dynamically from model + VRAM ÷ ${parNum} slot(s)`;
  }else{
    msg=currentLang==="ar"
      ?"السياق لكل قناة: AUTO يحسب أكبر سياق من النموذج وVRAM؛ يضيف قنوات فقط عند ≥65,536 توكن/قناة"
      :"Per-slot context: AUTO sizes context dynamically from model + VRAM; adds slots only while ≥65,536 tokens/slot";
  }
  el.textContent=msg;
  el.classList.toggle("is-warning",warn);
}
function updateVramWarning(){
  const warnEl=$("vram-warning");
  const textEl=$("vram-warning-text");
  const filename=$("model-file").value;
  const file=loadedFiles.find(f=>f.filename===filename);
  if(!file||!file.size_bytes||file.size_bytes<=0){
    warnEl.hidden=true;
    textEl.textContent="";
    return;
  }
  const mmBytes=loadedRepoVision&&loadedMmproj?.size_bytes?Number(loadedMmproj.size_bytes):0;
  const fileGb=(file.size_bytes+(Number.isFinite(mmBytes)&&mmBytes>0?mmBytes:0))/(1024**3);
  const estimated=fileGb*1.15;
  const gpu=($("gpu-selection")?.value||"AUTO").toUpperCase();
  let msg="";
  if(gpu==="A100"){
    if(estimated>37.5)msg=`Selected file (${fileGb.toFixed(2)} GB) likely exceeds A100 GPU VRAM (~40 GB total). Consider a smaller quantization.`;
    else if(estimated>22.0)msg=`Selected file (${fileGb.toFixed(2)} GB) fits A100 (~40 GB) only; L4 and T4 fallbacks will be skipped if A100 has no capacity.`;
  }else if(gpu==="L4"){
    if(estimated>22.0)msg=`Selected file (${fileGb.toFixed(2)} GB) likely exceeds L4 GPU VRAM (~24 GB total). Consider a smaller quantization or A100.`;
    else if(estimated>14.0)msg=`Selected file (${fileGb.toFixed(2)} GB) fits L4 (~24 GB); T4 fallback will be skipped if L4 has no capacity.`;
  }else if(gpu==="T4"){
    if(estimated>14.0)msg=`Selected file (${fileGb.toFixed(2)} GB) likely exceeds T4 GPU VRAM (~15 GB total). Consider a smaller quantization, L4, or A100.`;
  }else{
    if(estimated>37.5)msg=`Selected file (${fileGb.toFixed(2)} GB) likely exceeds A100 (~40 GB), L4 (~24 GB), and T4 (~15 GB) GPU VRAM. Consider a smaller quantization.`;
    else if(estimated>22.0)msg=`Selected file (${fileGb.toFixed(2)} GB) requires A100 (~40 GB); L4 and T4 fallbacks will be skipped.`;
    else if(estimated>14.0)msg=`Selected file (${fileGb.toFixed(2)} GB) exceeds T4 (~15 GB); requires A100 (~40 GB) or L4 (~24 GB), and T4 fallback will be skipped.`;
  }
  const trimmed=String(msg||"").trim();
  warnEl.hidden=!trimmed;
  textEl.textContent=trimmed;
}
function isValidRepoId(value){return /^[^/\s]+\/[^/\s]+$/.test((value||"").trim());}
function setSearchButtonText(text){
  const btn=$("search-models");
  if(!btn)return;
  const span=btn.querySelector("span");
  if(span)span.textContent=text;
  else btn.textContent=text;
}
function familyBadgeClass(family){
  const f=String(family||"").toLowerCase();
  if(f.includes("qwen"))return "badge-qwen";
  if(f.includes("meta")||f.includes("llama"))return "badge-meta";
  if(f.includes("mistral"))return "badge-mistral";
  if(f.includes("google")||f.includes("gemma"))return "badge-google";
  if(f.includes("deepseek"))return "badge-deepseek";
  if(f.includes("microsoft")||f.includes("phi"))return "badge-microsoft";
  return "badge-qwen";
}
function deriveBadgeText(item){
  if(item?.badge)return String(item.badge).slice(0,2).toUpperCase();
  const parts=String(item?.name||"M").trim().split(/[\s-]+/).filter(Boolean);
  if(parts.length>=2)return (parts[0][0]+parts[1][0]).toUpperCase();
  return String(item?.name||"MD").slice(0,2).toUpperCase();
}
function makeSvgIcon(symbolId, extraClass=""){
  const svgNS="http://www.w3.org/2000/svg";
  const svg=document.createElementNS(svgNS,"svg");
  svg.setAttribute("class",`ico ico-sm${extraClass?` ${extraClass}`:""}`);
  svg.setAttribute("aria-hidden","true");
  const use=document.createElementNS(svgNS,"use");
  use.setAttribute("href",symbolId);
  svg.append(use);
  return svg;
}
function formatMmprojTitle(mmproj){
  if(!mmproj||!mmproj.filename)return "";
  const sz=formatFileSize(mmproj.size_bytes);
  return sz?`${mmproj.filename} (${sz})`:String(mmproj.filename);
}
function makeVisionBadge(mmproj=null){
  const badge=document.createElement("span");
  badge.className="vision-badge";
  badge.dataset.visionMarker="true";
  const title=formatMmprojTitle(mmproj);
  if(title)badge.title=title;
  badge.append(makeSvgIcon("#i-image"));
  const lbl=document.createElement("span");
  lbl.textContent=t("visionBadge");
  badge.append(lbl);
  return badge;
}
function setVisionBadgeState(el, isVision, mmproj=null){
  if(!el)return;
  const active=isVision===true;
  el.hidden=!active;
  const title=active?formatMmprojTitle(mmproj):"";
  if(title)el.title=title;
  else el.removeAttribute("title");
  const lbl=el.querySelector("span");
  if(lbl)lbl.textContent=t("visionBadge");
}
function extractQuantAndFamily(filename){
  const base=String(filename||"").split("/").pop().replace(/\.gguf$/i,"");
  const m=base.match(/(?<![A-Za-z0-9])(I?Q\d+(?:_[A-Z0-9]+)*|BF16|F16|F32|FP16|FP32)(?![A-Za-z0-9])/i);
  if(!m)return {exact:null,family:null};
  let exact=m[1].toUpperCase();
  if(exact==="FP16")exact="F16";
  else if(exact==="FP32")exact="F32";
  const fm=exact.match(/^I?(Q\d+)/i);
  return {exact,family:fm?fm[1].toUpperCase():exact};
}
function mmprojSortCmp(a,b){
  const aSz=Number(a?.size_bytes||0);
  const bSz=Number(b?.size_bytes||0);
  const aHas=Number.isFinite(aSz)&&aSz>0;
  const bHas=Number.isFinite(bSz)&&bSz>0;
  if(aHas!==bHas)return aHas?-1:1;
  if(aHas&&aSz!==bSz)return aSz-bSz;
  return String(a?.filename||"").toLowerCase().localeCompare(String(b?.filename||"").toLowerCase());
}
function pickClientMmproj(mmprojFiles, selectedFilename){
  if(!Array.isArray(mmprojFiles)||!mmprojFiles.length)return null;
  if(mmprojFiles.length===1)return mmprojFiles[0];
  const ref=(selectedFilename&&selectedFilename!=="__auto__")?selectedFilename:lastLoadedRecommendedFilename;
  const {exact,family}=extractQuantAndFamily(ref);
  if(exact){
    const exactMatches=mmprojFiles.filter(m=>extractQuantAndFamily(m.filename).exact===exact).sort(mmprojSortCmp);
    if(exactMatches.length)return exactMatches[0];
  }
  if(family){
    const famMatches=mmprojFiles.filter(m=>extractQuantAndFamily(m.filename).family===family).sort(mmprojSortCmp);
    if(famMatches.length)return famMatches[0];
  }
  return [...mmprojFiles].sort(mmprojSortCmp)[0];
}
async function selectModelAndLoad(item, switchToModel=false){
  if(!item||!item.repo_id)return;
  if(switchToModel)showTab("model");
  $("repo-id").value=item.repo_id;
  searchResults=[];
  const sr=$("search-results");
  if(sr){sr.replaceChildren();sr.hidden=true;}
  const selName=$("selected-model-name");
  if(selName)selName.textContent=item.repo_id;
  setVisionBadgeState($("selected-model-vision"),item.vision===true,item.mmproj||null);
  const selBanner=$("selected-model-banner");
  if(selBanner)selBanner.hidden=false;
  syncSelectedRecCard(item.repo_id);
  highlightFilledModelFields();
  await loadFiles(true,item.filename||"");
  highlightFilledModelFields();
}
async function searchModels(){
  const input=$("repo-id")||$("model-search");
  const query=(input?.value||"").trim();
  if(!query){notify(t("searchHf"),"warning");return;}
  if(isValidRepoId(query)){await loadFiles(true);return;}
  const btn=$("search-models");
  btn.disabled=true;
  setSearchButtonText(t("searching"));
  const resultsEl=$("search-results");
  resultsEl.hidden=false;
  resultsEl.replaceChildren();
  try{
    const data=await api(`/api/hf/search?q=${encodeURIComponent(query)}`);
    searchResults=data.items||[];
    if(!searchResults.length){appendLog(t("noGguf"),"warning");return;}
    for(const item of searchResults){
      const button=document.createElement("button");
      button.type="button";
      button.className="search-result";
      const name=document.createElement("b");
      name.className="ltr-val";
      name.textContent=item.repo_id;
      const meta=document.createElement("small");
      meta.textContent=`${Number(item.downloads||0).toLocaleString()} downloads`;
      button.append(name,meta);
      button.onclick=()=>{selectModelAndLoad({repo_id:item.repo_id,filename:""},false);};
      resultsEl.append(button);
    }
  }catch(e){notify(e.message,"error");}
  finally{btn.disabled=false;setSearchButtonText(t("search"));}
}
function formatFileSize(bytes){
  if(bytes===null||bytes===undefined||bytes==="")return "";
  const n=Number(bytes);
  if(!Number.isFinite(n)||n<=0)return "";
  if(n>=1024**3)return `${(n/1024**3).toFixed(2)} GB`;
  if(n>=1024**2)return `${(n/1024**2).toFixed(1)} MB`;
  if(n>=1024)return `${(n/1024).toFixed(1)} KB`;
  return `${Math.round(n)} B`;
}
function formatCtxShort(tokens){
  const n=Number(tokens||0);
  if(n>=1024)return `${Math.round(n/1024)}k`;
  return String(n);
}
function syncSelectedRecCard(repoId=""){
  const activeRepo=String(repoId||"").trim();
  document.querySelectorAll(".rec-card").forEach(card=>{
    const selected=!!activeRepo&&card.dataset.repoId===activeRepo;
    card.classList.toggle("is-selected",selected);
    const cta=card.querySelector(".rec-card-cta");
    if(cta){
      const label=cta.querySelector("span:first-child");
      const arrow=cta.querySelector("span:last-child");
      if(label)label.textContent=selected?t("modelSelected"):t("useThisModel");
      if(arrow)arrow.textContent=selected?"✓":(currentLang==="ar"?"←":"→");
    }
  });
  document.querySelectorAll(".catalog-row[data-repo-id]").forEach(row=>{
    const selected=!!activeRepo&&row.dataset.repoId===activeRepo;
    row.classList.toggle("is-selected",selected);
    const btn=row.querySelector(".catalog-use-btn");
    if(btn&&!btn.disabled){
      btn.className=`button ${selected?"button-primary":"button-secondary"} catalog-use-btn`;
      btn.replaceChildren();
      const label=document.createElement("span");
      label.textContent=selected?t("modelSelected"):t("useThisModel");
      btn.append(label,makeSvgIcon(selected?"#i-check":"#i-arrow",selected?"":"ico-flip"));
    }
  });
}
function highlightFilledModelFields(){
  const targets=[$("selected-model-banner"),$("repo-id"),$("model-file")].filter(Boolean);
  clearTimeout(highlightTimer);
  targets.forEach(el=>el.classList.add("field-highlight"));
  highlightTimer=setTimeout(()=>{
    targets.forEach(el=>el.classList.remove("field-highlight"));
  },1800);
}
function renderRecommendationsError(gpu="AUTO"){
  const list=$("rec-list");
  if(!list)return;
  list.replaceChildren();
  const box=document.createElement("div");
  box.className="rec-state rec-state-error";
  box.setAttribute("role","alert");
  const msg=document.createElement("span");
  msg.textContent=t("recError");
  const retryBtn=document.createElement("button");
  retryBtn.type="button";
  retryBtn.id="retry-recs";
  retryBtn.className="button button-secondary";
  retryBtn.textContent=t("retry");
  retryBtn.addEventListener("click",()=>loadRecommendations(gpu));
  box.append(msg,retryBtn);
  list.append(box);
}
function renderRecommendations(payload){
  const list=$("rec-list");
  const tierText=$("rec-tier-text");
  const meta=$("rec-meta");
  if(!list||!payload)return;
  lastRecPayload=payload;
  lastRecError="";
  const eff=payload.effective_tier||"T4";
  const req=payload.requested_tier||"AUTO";
  const vram=Number(payload.vram_gb||15);
  if(tierText)tierText.textContent=`${eff} · ${vram} GB`;
  if(meta){
    const parts=[];
    if(req==="AUTO"&&eff==="T4")parts.push(t("recAutoNote"));
    if(payload.verified_date)parts.push(`${t("recVerified")} ${payload.verified_date}`);
    meta.textContent=parts.join(" · ");
  }
  const fitsChip=$("catalog-filter-fits");
  if(fitsChip)fitsChip.textContent=`${t("filterFits")} ${eff} ${vram} GB`;
  list.replaceChildren();
  const items=Array.isArray(payload.items)?payload.items:[];
  if(!items.length){
    const empty=document.createElement("div");
    empty.className="rec-state";
    empty.setAttribute("role","status");
    const msg=document.createElement("span");
    msg.textContent=t("recEmpty");
    empty.append(msg);
    list.append(empty);
    renderCatalog(payload);
    return;
  }
  const currentRepo=($("repo-id")?.value||"").trim();
  const featured=items.slice(0,4);
  for(const item of featured){
    const btn=document.createElement("button");
    btn.type="button";
    const isSelected=!!currentRepo&&currentRepo===item.repo_id;
    btn.className=`rec-card${isSelected?" is-selected":""}`;
    btn.dataset.repoId=item.repo_id;
    btn.dataset.filename=item.filename;
    btn.title=item.repo_id;

    const top=document.createElement("div");
    top.className="rec-card-top";
    const badge=document.createElement("span");
    badge.className=`model-badge ${familyBadgeClass(item.family)}`;
    badge.textContent=deriveBadgeText(item);
    const titleWrap=document.createElement("span");
    titleWrap.className="rec-card-title-wrap";
    const titleRow=document.createElement("span");
    titleRow.className="rec-card-title-row";
    const name=document.createElement("b");
    name.textContent=item.name;
    titleRow.append(name);
    if(item.vision===true)titleRow.append(makeVisionBadge(item.mmproj||null));
    const metaRow=document.createElement("span");
    metaRow.className="rec-card-meta-row";
    const quant=document.createElement("code");
    quant.className="rec-quant-badge";
    quant.textContent=item.quant;
    const selPill=document.createElement("span");
    selPill.className="rec-selected-pill";
    selPill.textContent=`✓ ${t("modelSelected")}`;
    metaRow.append(quant,selPill);
    titleWrap.append(titleRow,metaRow);
    top.append(badge,titleWrap);

    const stats=document.createElement("div");
    stats.className="rec-card-stats";
    const sizeStat=document.createElement("span");
    sizeStat.className="rec-stat-item ltr-val";
    sizeStat.append(makeSvgIcon("#i-drive"),document.createTextNode(`${Number(item.size_gb||0).toFixed(2)} GB`));
    const ctxStat=document.createElement("span");
    ctxStat.className="rec-stat-item ltr-val";
    ctxStat.append(makeSvgIcon("#i-context"),document.createTextNode(`${formatCtxShort(item.expected_context)} ${t("recCtxLabel")}`));
    stats.append(sizeStat,ctxStat);

    const traits=document.createElement("div");
    traits.className="rec-traits";
    if(item.traits){
      traits.append(makeSvgIcon("#i-bolt"),document.createTextNode(item.traits));
    }else if(item.repo_id){
      traits.textContent=item.repo_id;
    }

    const vramPct=item.vram_pct!=null?Number(item.vram_pct):Math.round((Number(item.size_gb||0)/Math.max(1,vram))*100);
    const vramWrap=document.createElement("div");
    vramWrap.className="rec-vram-wrap";
    const track=document.createElement("div");
    track.className="progress-track";
    const fill=document.createElement("div");
    fill.className="progress-fill";
    fill.style.width=`${Math.max(4,Math.min(100,vramPct))}%`;
    track.append(fill);
    const pctLabel=document.createElement("span");
    pctLabel.className="rec-vram-pct ltr-val";
    pctLabel.textContent=`~${vramPct}% ${t("ofVram")}`;
    vramWrap.append(track,pctLabel);

    const cta=document.createElement("div");
    cta.className="rec-card-cta";
    const ctaLabel=document.createElement("span");
    ctaLabel.textContent=isSelected?t("modelSelected"):t("useThisModel");
    const ctaArrow=document.createElement("span");
    ctaArrow.setAttribute("aria-hidden","true");
    ctaArrow.textContent=isSelected?"✓":(currentLang==="ar"?"←":"→");
    cta.append(ctaLabel,ctaArrow);

    btn.append(top,stats,traits,vramWrap,cta);
    btn.addEventListener("click",()=>selectModelAndLoad(item,false));
    list.append(btn);
  }
  renderCatalog(payload);
}
function renderCatalog(payload){
  const list=$("catalog-list");
  const countEl=$("catalog-count");
  const footerNote=$("catalog-footer-note");
  if(!list)return;
  const eff=(payload?.effective_tier)||"T4";
  const vram=Number(payload?.vram_gb||15);
  const fitsChip=$("catalog-filter-fits");
  if(fitsChip)fitsChip.textContent=`${t("filterFits")} ${eff} ${vram} GB`;
  if(footerNote&&payload?.verified_date){
    footerNote.textContent=`${t("catalogFooterNote")} (${t("recVerified")} ${payload.verified_date})`;
  }
  const source=Array.isArray(payload?.catalog)?payload.catalog:(Array.isArray(payload?.items)?payload.items:[]);
  const q=catalogSearch.trim().toLowerCase();
  const filtered=source.filter(item=>{
    const cats=Array.isArray(item.categories)?item.categories.map(c=>String(c).toLowerCase()):[];
    const fits=item.fits_gpu!==false;
    if(catalogFilter==="fits"&&!fits)return false;
    if(catalogFilter==="vision"&&item.vision!==true)return false;
    if(["coding","chat","small"].includes(catalogFilter)&&!cats.includes(catalogFilter))return false;
    if(q){
      const hay=[item.name,item.repo_id,item.family,item.quant,item.traits,item.description,...cats].join(" ").toLowerCase();
      if(!hay.includes(q))return false;
    }
    return true;
  });
  const sorted=[...filtered];
  if(catalogSort==="size_asc")sorted.sort((a,b)=>Number(a.size_bytes||0)-Number(b.size_bytes||0));
  else if(catalogSort==="size_desc")sorted.sort((a,b)=>Number(b.size_bytes||0)-Number(a.size_bytes||0));
  else if(catalogSort==="context_desc")sorted.sort((a,b)=>Number(b.expected_context||0)-Number(a.expected_context||0));
  else if(catalogSort==="name_asc")sorted.sort((a,b)=>String(a.name||"").localeCompare(String(b.name||"")));
  if(countEl){
    countEl.textContent=`${sorted.length} ${sorted.length===1?t("modelWord"):t("modelsWord")}`;
  }
  list.replaceChildren();
  if(!sorted.length){
    const empty=document.createElement("div");
    empty.className="catalog-empty";
    const msg=document.createElement("p");
    msg.textContent=t("noMatchingModels");
    const resetBtn=document.createElement("button");
    resetBtn.type="button";
    resetBtn.id="reset-catalog-filters";
    resetBtn.className="button button-secondary btn-sm";
    resetBtn.textContent=t("resetFilters");
    resetBtn.onclick=()=>{
      catalogFilter="all";
      catalogSearch="";
      catalogSort="recommended";
      const sEl=$("catalog-search");if(sEl)sEl.value="";
      const sortEl=$("catalog-sort");if(sortEl)sortEl.value="recommended";
      document.querySelectorAll("[data-catalog-filter]").forEach(c=>{
        const on=c.dataset.catalogFilter==="all";
        c.classList.toggle("active",on);
        c.setAttribute("aria-pressed",String(on));
      });
      renderCatalog(lastRecPayload);
    };
    empty.append(msg,resetBtn);
    list.append(empty);
    return;
  }
  const currentRepo=($("repo-id")?.value||"").trim();
  for(const item of sorted){
    const fits=item.fits_gpu!==false;
    const isSelected=!!currentRepo&&currentRepo===item.repo_id;
    const row=document.createElement("div");
    row.className=`catalog-row${fits?"":" is-oversized"}${isSelected?" is-selected":""}`;
    row.dataset.repoId=item.repo_id;
    row.dataset.fits=String(fits);

    const modelCell=document.createElement("div");
    modelCell.className="catalog-model-cell";
    const badge=document.createElement("span");
    badge.className=`model-badge ${familyBadgeClass(item.family)}`;
    badge.textContent=deriveBadgeText(item);
    const info=document.createElement("div");
    info.className="catalog-model-info";
    const title=document.createElement("div");
    title.className="catalog-model-title";
    const b=document.createElement("b");
    b.textContent=item.name;
    const quant=document.createElement("code");
    quant.className="rec-quant-badge";
    quant.textContent=item.quant;
    title.append(b);
    if(item.vision===true)title.append(makeVisionBadge(item.mmproj||null));
    title.append(quant);
    if(item.family){
      const fam=document.createElement("span");
      fam.className="catalog-family";
      fam.textContent=`· ${item.family}`;
      title.append(fam);
    }
    const desc=document.createElement("p");
    desc.className="catalog-desc";
    desc.textContent=item.description||item.repo_id;
    info.append(title,desc);
    modelCell.append(badge,info);

    const sizePill=document.createElement("span");
    sizePill.className="catalog-metric-pill ltr-val";
    sizePill.append(makeSvgIcon("#i-drive"),document.createTextNode(`${Number(item.size_gb||0).toFixed(2)} GB`));

    const ctxPill=document.createElement("span");
    ctxPill.className="catalog-metric-pill ltr-val";
    ctxPill.append(makeSvgIcon("#i-context"),document.createTextNode(`${formatCtxShort(item.expected_context)} ${t("contextWord")}`));

    const fitPill=document.createElement("span");
    fitPill.className=`fit-pill ${fits?"fit-pill-ok":"fit-pill-warn"}`;
    fitPill.append(makeSvgIcon(fits?"#i-check":"#i-alert"),document.createTextNode(fits?t("fitsYourGpu"):`${t("tooLargeFor")} ${eff}`));

    const useBtn=document.createElement("button");
    useBtn.type="button";
    useBtn.className=`button ${isSelected?"button-primary":"button-secondary"} catalog-use-btn`;
    useBtn.disabled=!fits;
    const lbl=document.createElement("span");
    lbl.textContent=isSelected?t("modelSelected"):t("useThisModel");
    useBtn.append(lbl,makeSvgIcon(isSelected?"#i-check":"#i-arrow",isSelected?"":"ico-flip"));
    if(fits){
      useBtn.addEventListener("click",()=>selectModelAndLoad(item,true));
    }

    row.append(modelCell,sizePill,ctxPill,fitPill,useBtn);
    list.append(row);
  }
}
async function loadRecommendations(gpuOverride=null,tierKeyOverride=""){
  if(uiLocked)return;
  const gpu=(gpuOverride||$("gpu-selection")?.value||"AUTO").toUpperCase();
  lastRecGpu=gpu;
  const list=$("rec-list");
  if(list&&!list.querySelector(".rec-card")){
    list.replaceChildren();
    const loading=document.createElement("div");
    loading.className="rec-state";
    loading.setAttribute("role","status");
    const msg=document.createElement("span");
    msg.textContent=t("recLoading");
    loading.append(msg);
    list.append(loading);
  }
  try{
    const data=await api(`/api/recommendations?gpu=${encodeURIComponent(gpu)}`);
    lastRecError="";
    if(tierKeyOverride)lastRecTierKey=tierKeyOverride;
    renderRecommendations(data);
  }catch(e){
    lastRecTierKey="";
    lastRecError=e?.message||t("recError");
    renderRecommendationsError(gpu);
  }
}
function updateGgufHint(){
  const badge=$("gguf-rec-badge");
  const hint=$("gguf-file-hint");
  const val=$("model-file")?.value||"";
  const isRec=!!val&&(val==="__auto__"||(!!lastLoadedRecommendedFilename&&val===lastLoadedRecommendedFilename));
  if(badge)badge.hidden=!isRec;
  if(hint){
    if(isRec)hint.textContent=t("ggufBestFitHint");
    else if(val)hint.textContent=t("ggufCustomHint");
    else hint.textContent=t("publicOnly");
  }
}
async function loadFiles(force=false, preferredFilename=""){
  const repo=$("repo-id").value.trim();
  if(!repo){notify(t("repoRequired"),"warning");return;}
  if(!force&&repo===loadedRepoId&&loadedFiles.length){
    if(preferredFilename&&loadedFiles.some(f=>f.filename===preferredFilename)){
      $("model-file").value=preferredFilename;
      $("quant-fallback-text").textContent="";
      $("quant-fallback-notice").hidden=true;
      updateVramWarning();
      updateGgufHint();
    }
    return;
  }
  $("files-loading").hidden=false;
  $("files-error").hidden=true;
  $("files-error-text").textContent="";
  $("quant-fallback-notice").hidden=true;
  $("quant-fallback-text").textContent="";
  $("vram-warning").hidden=true;
  $("vram-warning-text").textContent="";
  try{
    const data=await api(`/api/hf/models/${encodeURIComponent(repo)}/files`);
    loadedRepoId=repo;
    loadedFiles=data.files||[];
    loadedRepoVision=data.vision===true;
    loadedMmprojFiles=Array.isArray(data.mmproj_files)?data.mmproj_files:(data.mmproj?[data.mmproj]:[]);
    loadedMmproj=data.mmproj||(data.mmproj_filename?{filename:data.mmproj_filename,size_bytes:data.mmproj_size_bytes}:null);
    const select=$("model-file");
    select.replaceChildren();
    const auto=document.createElement("option");
    auto.value="__auto__";
    auto.textContent=currentLang==="ar"?"اختيار Quantization تلقائيًا حسب GPU (موصى به)":"Auto-select quantization for allocated GPU (recommended)";
    select.append(auto);
    for(const file of loadedFiles){
      const option=document.createElement("option");
      option.value=file.filename;
      const formattedSize=formatFileSize(file.size_bytes);
      option.textContent=formattedSize?`${file.filename} · ${formattedSize}`:file.filename;
      select.append(option);
    }
    const rec=data.recommended;
    lastLoadedRecommendedFilename=rec?.filename||"";
    if(preferredFilename&&loadedFiles.some(f=>f.filename===preferredFilename)){
      select.value=preferredFilename;
      $("quant-fallback-text").textContent="";
      $("quant-fallback-notice").hidden=true;
    }else{
      if(rec?.filename&&loadedFiles.some(f=>f.filename===rec.filename)){
        select.value=rec.filename;
      }
      const fallbackReason=rec&&!rec.q4_k_m_found?String(rec.fallback_reason||"").trim():"";
      if(fallbackReason){
        $("quant-fallback-text").textContent=fallbackReason;
        $("quant-fallback-notice").hidden=false;
      }else{
        $("quant-fallback-text").textContent="";
        $("quant-fallback-notice").hidden=true;
      }
    }
    if(loadedRepoVision&&loadedMmprojFiles.length){
      loadedMmproj=pickClientMmproj(loadedMmprojFiles,select.value)||loadedMmproj;
    }
    const selName=$("selected-model-name");
    if(selName)selName.textContent=repo;
    const selBanner=$("selected-model-banner");
    if(selBanner)selBanner.hidden=false;
    setVisionBadgeState($("selected-model-vision"),loadedRepoVision,loadedMmproj);
    updateVramWarning();
    updateGgufHint();
    notify(t("filesLoaded"),"success");
  }catch(e){
    loadedRepoId="";
    loadedFiles=[];
    loadedRepoVision=false;
    loadedMmproj=null;
    loadedMmprojFiles=[];
    lastLoadedRecommendedFilename="";
    setVisionBadgeState($("selected-model-vision"),false,null);
    $("files-error-text").textContent=e.message;
    $("files-error").hidden=false;
    updateGgufHint();
    notify(e.message,"error");
  }finally{
    $("files-loading").hidden=true;
  }
}
function renderUsagePreset(preset){
  const active=preset||"agent";
  document.querySelectorAll("[data-preset]").forEach(btn=>{
    const isActive=btn.dataset.preset===active;
    btn.classList.toggle("active",isActive);
    btn.setAttribute("aria-pressed",String(isActive));
  });
  const badge=$("preset-custom-badge");
  if(badge)badge.hidden=active!=="custom";
}
function applyUsagePreset(preset){
  const cfg=USAGE_PRESETS[preset];
  if(!cfg)return;
  currentUsagePreset=preset;
  $("context-size").value=cfg.context_size;
  $("parallel-requests").value=cfg.parallel_requests;
  const pcEl=$("prompt-caching");
  if(pcEl)pcEl.checked=!!cfg.prompt_caching;
  renderUsagePreset(preset);
  syncToggleStates();
  updatePerSlotContext();
  updateSettings({usage_preset:preset,context_size:cfg.context_size,parallel_requests:cfg.parallel_requests,prompt_caching:!!cfg.prompt_caching});
}
function markPresetCustom(patch){
  currentUsagePreset="custom";
  renderUsagePreset("custom");
  updatePerSlotContext();
  updateSettings({...patch,usage_preset:"custom"});
}
async function startSession(){const repo=$("repo-id").value.trim(),filename=$("model-file").value;if(!repo||!filename){notify(t("modelSelectError"),"warning");return;}const gpu_selection=$("gpu-selection").value||"AUTO",context_size=$("context-size").value||"AUTO",parallel_requests=$("parallel-requests").value||"AUTO",prompt_caching=$("prompt-caching")?$("prompt-caching").checked:true;const btn=$("start-session");btn.disabled=true;try{await api("/api/session/start",{method:"POST",body:JSON.stringify({repo_id:repo,filename,gpu_selection,context_size,parallel_requests,usage_preset:currentUsagePreset,prompt_caching})});notify(t("starting"),"info");showTab("dashboard");await refreshState();}catch(e){notify(e.message,"error");}finally{btn.disabled=false;}}
async function stopSession(){if(!confirm(t("stopConfirm")))return;try{const res=await api("/api/session/stop",{method:"POST"});if(res?.stopped===false){notify(t("stopFailed"),"warning");}else{notify(t("sessionStopped"),"info");}await refreshState();}catch(e){notify(e.message,"error");}}
async function quickRestart(){if(!confirm(t("restartConfirm")))return;try{await api("/api/session/restart",{method:"POST"});notify(t("starting"),"info");await refreshState();}catch(e){notify(e.message,"error");}}
async function startAuth(){
  lastOpenedAuthUrl="";
  lastAutoSubmittedCode="";
  setAuthError("");
  try{
    const res=await api("/api/auth/start",{method:"POST"});
    notify(t("authStarted"),"info");
    if(res?.auth_url)openAuthUrlOnce(res.auth_url);
    await refreshState();
  }catch(e){notify(e.message,"error");}
}
async function submitAuthCode(isAuto=false){
  const code=$("auth-code").value.trim();
  if(!code){if(!isAuto)notify(t("enterAuthCode"),"warning");return;}
  if(authSubmitting)return;
  if(isAuto&&code===lastAutoSubmittedCode)return;
  authSubmitting=true;
  if(isAuto)lastAutoSubmittedCode=code;
  setAuthError("");
  try{
    await api("/api/auth/code",{method:"POST",body:JSON.stringify({code})});
    notify(t("codeSent"),"info");
  }catch(e){
    setAuthError(e.message);
    notify(e.message,"error");
  }finally{
    authSubmitting=false;
  }
}
async function signOutAuth(){
  const activeStates=new Set(["running","provisioning","bootstrapping","building","downloading_model","connecting_tunnel","reconnecting","stale"]);
  const isActive=activeStates.has(currentSessionState.status)||!!currentSessionState.session_name;
  const finishSignedOut=async()=>{
    $("auth-code").value="";
    lastAutoSubmittedCode="";
    setAuthError("");
    notify(t("signedOutToast"),"info");
    await refreshState();
  };
  const offerForceSignOut=async(err)=>{
    setAuthError(err.message);
    notify(err.message,"error");
    if(!confirm(t("signOutForceConfirm")))return;
    try{
      await api("/api/auth/signout",{method:"POST",body:JSON.stringify({stop_active_session:false,force_signout:true})});
      await finishSignedOut();
    }catch(forceErr){
      setAuthError(forceErr.message);
      notify(forceErr.message,"error");
    }
  };
  try{
    await api("/api/auth/signout",{method:"POST",body:JSON.stringify({stop_active_session:false})});
    await finishSignedOut();
  }catch(e){
    if(e.status===409&&e.code==="stop_failed"){
      await offerForceSignOut(e);
      return;
    }
    if(e.status===409&&e.code==="session_active"||(isActive&&e.status===409)){
      if(!confirm(t("signOutConfirmActive")))return;
      try{
        await api("/api/auth/signout",{method:"POST",body:JSON.stringify({stop_active_session:true})});
        await finishSignedOut();
      }catch(retryErr){
        if(retryErr.status===409&&retryErr.code==="stop_failed"){
          await offerForceSignOut(retryErr);
          return;
        }
        setAuthError(retryErr.message);
        notify(retryErr.message,"error");
      }
      return;
    }
    setAuthError(e.message);
    notify(e.message,"error");
  }
}
async function confirmCliV1Migration(){
  try{
    await api("/api/auth/cli-v1-migration",{method:"POST",body:JSON.stringify({enabled:true,confirm_authenticated:true})});
    notify(t("cliV1EnabledToast"),"success");
    await refreshState();
  }catch(e){
    setAuthError(e.message);
    notify(e.message,"error");
  }
}
async function disableCliV1Migration(){
  try{
    await api("/api/auth/cli-v1-migration",{method:"POST",body:JSON.stringify({enabled:false,confirm_authenticated:false})});
    notify(t("cliV1DisabledToast"),"info");
    await refreshState();
  }catch(e){
    setAuthError(e.message);
    notify(e.message,"error");
  }
}
async function updateSettings(patch){try{const res=await api("/api/settings",{method:"PATCH",body:JSON.stringify(patch)});if(lastStateData){lastStateData.settings={...(lastStateData.settings||{}),...(res?.settings||patch)};}notify(t("saved"),"success");}catch(e){notify(e.message,"error");}}
async function copyText(text, btn=null){
  try{
    await navigator.clipboard.writeText(text);
    notify(t("copyDone"),"success");
    if(btn){
      clearTimeout(btn._copyTimer);
      btn.textContent=t("copied");
      btn.classList.add("is-copied");
      btn._copyTimer=setTimeout(()=>{btn.textContent=t("copy");btn.classList.remove("is-copied");},1800);
    }
  }catch{
    notify("Clipboard permission unavailable.","warning");
  }
}

// Navigation and interactions
document.querySelectorAll("[data-tab]").forEach(el=>el.addEventListener("click",(ev)=>{
  if(el.tagName==="A")ev.preventDefault();
  showTab(el.dataset.tab);
}));
window.addEventListener("hashchange",()=>showTab(tabFromHash(),false));
$("go-model").onclick=()=>showTab("model");$("search-models").onclick=searchModels;$("retry-load-files").onclick=()=>loadFiles(true);$("change-model").onclick=()=>{$("selected-model-banner").hidden=true;loadedRepoVision=false;loadedMmproj=null;loadedMmprojFiles=[];setVisionBadgeState($("selected-model-vision"),false,null);$("search-results").hidden=false;($("repo-id")||$("model-search"))?.focus();};$("model-file").addEventListener("change",()=>{if(loadedRepoVision&&loadedMmprojFiles.length){loadedMmproj=pickClientMmproj(loadedMmprojFiles,$("model-file").value)||loadedMmproj;setVisionBadgeState($("selected-model-vision"),loadedRepoVision,loadedMmproj);}updateVramWarning();updateGgufHint();});
if($("catalog-search"))$("catalog-search").addEventListener("input",(e)=>{catalogSearch=e.target.value||"";renderCatalog(lastRecPayload);});
if($("catalog-sort"))$("catalog-sort").addEventListener("change",(e)=>{catalogSort=e.target.value||"recommended";renderCatalog(lastRecPayload);});
document.querySelectorAll("[data-catalog-filter]").forEach(btn=>btn.addEventListener("click",()=>{
  catalogFilter=btn.dataset.catalogFilter||"all";
  document.querySelectorAll("[data-catalog-filter]").forEach(b=>{
    const on=b===btn;
    b.classList.toggle("active",on);
    b.setAttribute("aria-pressed",String(on));
  });
  renderCatalog(lastRecPayload);
}));
$("repo-id").addEventListener("input",()=>{clearTimeout(repoLoadTimer);const val=$("repo-id").value.trim();if(val!==loadedRepoId){loadedRepoVision=false;loadedMmproj=null;loadedMmprojFiles=[];setVisionBadgeState($("selected-model-vision"),false,null);}syncSelectedRecCard(val);if(isValidRepoId(val)){repoLoadTimer=setTimeout(()=>loadFiles(),500);}});
$("repo-id").addEventListener("blur",()=>{clearTimeout(repoLoadTimer);const val=$("repo-id").value.trim();if(isValidRepoId(val)&&val!==loadedRepoId)loadFiles();});
$("repo-id").addEventListener("keydown",(ev)=>{if(ev.key==="Enter"){ev.preventDefault();clearTimeout(repoLoadTimer);if(isValidRepoId($("repo-id").value))loadFiles(true);}});
$("start-session").onclick=startSession;$("stop-session").onclick=stopSession;$("quick-restart").onclick=quickRestart;$("auth-start").onclick=startAuth;$("auth-signout").onclick=signOutAuth;$("auth-submit").onclick=()=>submitAuthCode(false);
$("auth-code").addEventListener("input",()=>{lastAutoSubmittedCode="";});
$("auth-code").addEventListener("paste",()=>{clearTimeout(pasteVerifyTimer);pasteVerifyTimer=setTimeout(()=>submitAuthCode(true),250);});
async function copyLogs(){
  const rows=Array.from(document.querySelectorAll("#log-list .log-line")).filter(r=>!r.hidden);
  if(!rows.length){notify(t("noLogsToCopy"),"info");return;}
  const text=rows.map(row=>{
    const ts=row.querySelector(".log-time")?.textContent?.trim()||"";
    const lvl=row.querySelector(".log-level")?.textContent?.trim()||"";
    const msg=row.querySelector(".log-message")?.textContent||"";
    return [ts,lvl,msg].filter(Boolean).join(" ");
  }).join("\n");
  try{
    await navigator.clipboard.writeText(text);
    notify(t("logsCopied"),"success");
  }catch{
    notify(t("logsCopyFailed"),"error");
  }
}
function clearAllLogs(){
  for(const id of ["log-list","session-log-list"]){
    const el=$(id);
    if(!el)continue;
    el.replaceChildren();
    const empty=document.createElement("div");
    empty.className="empty-state";
    const p=document.createElement("p");
    p.textContent=t("noLogs");
    empty.append(p);
    el.append(empty);
  }
  const f=$("log-filter");if(f)f.value="";
  updateLogCount();
}
$("copy-logs").onclick=copyLogs;
if($("session-copy-logs"))$("session-copy-logs").onclick=copyLogs;
if($("log-filter"))$("log-filter").addEventListener("input",applyLogFilter);
$("clear-logs").onclick=clearAllLogs;
if($("session-clear-logs"))$("session-clear-logs").onclick=clearAllLogs;
if($("copy-session-id"))$("copy-session-id").onclick=()=>{
  const raw=(currentSessionState?.session_name||"").trim();
  if(raw)copyText(raw,$("copy-session-id"));
};
if($("session-prompt-caching"))$("session-prompt-caching").onchange=e=>{
  const on=!!e.target.checked;
  const mainPc=$("prompt-caching");
  if(mainPc)mainPc.checked=on;
  const st=$("session-prompt-cache-state");
  if(st){st.textContent=on?t("stateOn"):t("stateOff");st.classList.toggle("is-on",on);}
  syncToggleStates();
  markPresetCustom({prompt_caching:on});
};
if($("session-idle-enabled"))$("session-idle-enabled").onchange=e=>{
  const enabled=!!e.target.checked;
  const mainIdle=$("idle-auto-stop-enabled");
  const minEl=$("idle-auto-stop-minutes");
  const minutes=Number(minEl?.value||30);
  if(mainIdle)mainIdle.checked=enabled;
  if(minEl)minEl.disabled=!enabled;
  const st=$("session-idle-state");
  if(st){st.textContent=enabled?t("stateOn"):t("stateOff");st.classList.toggle("is-on",enabled);}
  syncIdleDurationButtons(minutes,enabled);
  syncToggleStates();
  updateSettings({idle_auto_stop_enabled:enabled,idle_auto_stop_minutes:minutes});
};
document.querySelectorAll("[data-idle-minutes]").forEach(btn=>btn.addEventListener("click",()=>{
  const minutes=Number(btn.dataset.idleMinutes||30);
  const minEl=$("idle-auto-stop-minutes");
  if(minEl)minEl.value=String(minutes);
  const enabled=!!$("session-idle-enabled")?.checked;
  syncIdleDurationButtons(minutes,enabled);
  updateSettings({idle_auto_stop_enabled:enabled,idle_auto_stop_minutes:minutes});
}));
document.querySelectorAll(".tool-card[data-tool]").forEach(btn=>btn.addEventListener("click",()=>renderToolSnippet(btn.dataset.tool)));
if($("copy-tool-snippet"))$("copy-tool-snippet").onclick=()=>{
  const cfg=getToolSnippetConfig(activeToolSnippet);
  copyText(cfg.code,$("copy-tool-snippet"));
};
// ===== Playground (Stage 4: in-memory only, strict DOM markdown, streaming SSE) =====
function playgroundShortModelName(session){
  const repo=String(session?.repo_id||"").trim();
  if(!repo)return "";
  const base=repo.split("/").pop()||repo;
  return base.replace(/-GGUF$/i,"");
}
function playgroundFormatClock(iso){
  const d=new Date(iso||Date.now());
  if(Number.isNaN(d.getTime()))return "";
  return d.toLocaleTimeString(currentLang==="ar"?"ar-EG":"en-US",{hour:"2-digit",minute:"2-digit"});
}
function derivePlaygroundMode(session){
  const st=String(session?.status||"idle").toLowerCase();
  if(st==="running")return "ready";
  if(st==="reconnecting")return "reconnecting";
  if(STARTING_STATES.has(st))return "starting";
  if(st==="error"||st==="stale"||st==="stopped")return "stopped";
  if(playgroundHadActiveSession&&st==="idle")return "stopped";
  return "no_session";
}
function makePlaygroundCopyBtn(getText){
  const btn=document.createElement("button");
  btn.type="button";
  btn.className="pg-copy-btn";
  const ico=makeSvgIcon("#i-copy");
  const lbl=document.createElement("span");
  lbl.textContent=t("pgCopyCodeLabel");
  btn.append(ico,lbl);
  btn.addEventListener("click",async()=>{
    try{
      await navigator.clipboard.writeText(String(getText()||""));
      notify(t("copyDone"),"success",{persist:false});
      clearTimeout(btn._copyTimer);
      lbl.textContent=t("copied");
      btn.classList.add("is-copied");
      btn._copyTimer=setTimeout(()=>{
        lbl.textContent=t("pgCopyCodeLabel");
        btn.classList.remove("is-copied");
      },1800);
    }catch{
      notify("Clipboard permission unavailable.","warning",{persist:false});
    }
  });
  return btn;
}
const PG_CODE_KEYWORDS=/^(?:def|class|return|import|from|as|with|for|in|if|elif|else|while|try|except|finally|raise|pass|break|continue|lambda|yield|async|await|None|True|False|and|or|not|is|const|let|var|function|export|default|new|this|typeof|null|true|false|SELECT|FROM|WHERE|JOIN|INSERT|UPDATE|DELETE|CREATE|TABLE|curl|echo|sudo|cd|ls|grep|cat|pip|python|python3|npm|docker)$/;
function highlightCodeDom(codeEl, rawCode, lang){
  codeEl.replaceChildren();
  const src=String(rawCode||"");
  const l=String(lang||"").toLowerCase();
  const enableHighlight=["python","py","js","javascript","ts","typescript","bash","sh","shell","json","sql"].includes(l)||!l;
  if(!enableHighlight){
    codeEl.textContent=src;
    return;
  }
  const lines=src.split("\n");
  for(let i=0;i<lines.length;i++){
    const line=lines[i];
    if(i>0)codeEl.append(document.createTextNode("\n"));
    let pos=0;
    while(pos<line.length){
      const rest=line.slice(pos);
      let m=null;
      // Comments (# or //)
      if((l==="python"||l==="py"||l==="bash"||l==="sh"||l==="shell"||!l)&&rest.startsWith("#")){
        const sp=document.createElement("span");sp.className="pg-tok-com";sp.textContent=rest;codeEl.append(sp);break;
      }
      if(["js","javascript","ts","typescript"].includes(l)&&rest.startsWith("//")){
        const sp=document.createElement("span");sp.className="pg-tok-com";sp.textContent=rest;codeEl.append(sp);break;
      }
      // Triple-quoted or single/double quoted strings
      if((m=rest.match(/^(?:"""[\s\S]*?"""|'''[\s\S]*?'''|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')/))){
        const sp=document.createElement("span");sp.className="pg-tok-str";sp.textContent=m[0];codeEl.append(sp);pos+=m[0].length;continue;
      }
      // Numbers
      if((m=rest.match(/^\b\d+(?:\.\d+)?\b/))){
        const sp=document.createElement("span");sp.className="pg-tok-num";sp.textContent=m[0];codeEl.append(sp);pos+=m[0].length;continue;
      }
      // Identifiers / keywords / function calls
      if((m=rest.match(/^[A-Za-z_][A-Za-z0-9_]*/))){
        const word=m[0];
        const nextChar=rest[word.length]||"";
        if(PG_CODE_KEYWORDS.test(word)){
          const sp=document.createElement("span");sp.className="pg-tok-kw";sp.textContent=word;codeEl.append(sp);
        }else if(nextChar==="("){
          const sp=document.createElement("span");sp.className="pg-tok-fn";sp.textContent=word;codeEl.append(sp);
        }else{
          codeEl.append(document.createTextNode(word));
        }
        pos+=word.length;
        continue;
      }
      codeEl.append(document.createTextNode(rest[0]));
      pos+=1;
    }
  }
}
function sanitizeSafeHttpUrl(raw){
  const s=String(raw||"").trim();
  if(!s)return "";
  try{
    const u=new URL(s);
    if(u.protocol==="http:"||u.protocol==="https:")return u.href;
  }catch{}
  return "";
}
function appendInlineMarkdownDom(parent, text){
  const src=String(text||"");
  const tokenRe=/(`[^`\n]+`|\*\*[^*\n]+\*\*|\*[^*\n]+\*|\[[^\]\n]+\]\(([^)\s]+)\))/g;
  let last=0;
  let m;
  while((m=tokenRe.exec(src))!==null){
    if(m.index>last){
      parent.append(document.createTextNode(src.slice(last,m.index)));
    }
    const tok=m[0];
    if(tok.startsWith("`")&&tok.endsWith("`")){
      const c=document.createElement("code");
      c.className="pg-inline-code";
      c.textContent=tok.slice(1,-1);
      parent.append(c);
    }else if(tok.startsWith("**")&&tok.endsWith("**")){
      const b=document.createElement("strong");
      appendInlineMarkdownDom(b,tok.slice(2,-2));
      parent.append(b);
    }else if(tok.startsWith("*")&&tok.endsWith("*")){
      const em=document.createElement("em");
      appendInlineMarkdownDom(em,tok.slice(1,-1));
      parent.append(em);
    }else if(tok.startsWith("[")){
      const closeIdx=tok.indexOf("](");
      const label=tok.slice(1,closeIdx);
      const href=sanitizeSafeHttpUrl(m[2]);
      if(href){
        const a=document.createElement("a");
        a.href=href;
        a.target="_blank";
        a.rel="noopener noreferrer";
        a.textContent=label;
        parent.append(a);
      }else{
        parent.append(document.createTextNode(label));
      }
    }else{
      parent.append(document.createTextNode(tok));
    }
    last=tokenRe.lastIndex;
  }
  if(last<src.length){
    parent.append(document.createTextNode(src.slice(last)));
  }
}
function renderMarkdownDom(container, rawText){
  container.replaceChildren();
  const src=String(rawText||"").replace(/\r\n/g,"\n");
  if(!src)return;
  const lines=src.split("\n");
  let i=0;
  while(i<lines.length){
    const line=lines[i];
    // Fenced code block (closed or still streaming open)
    const fenceMatch=line.match(/^\s*```([^\n]*)$/);
    if(fenceMatch){
      const rawLang=fenceMatch[1].trim().split(/\s+/)[0]||"";
      const safeLang=rawLang.replace(/[^A-Za-z0-9_+#.-]/g,"").slice(0,24)||"text";
      const codeLines=[];
      i+=1;
      while(i<lines.length&&!/^\s*```\s*$/.test(lines[i])){
        codeLines.push(lines[i]);
        i+=1;
      }
      if(i<lines.length&&/^\s*```\s*$/.test(lines[i]))i+=1;
      const codeText=codeLines.join("\n");
      const wrap=document.createElement("div");
      wrap.className="pg-code-block";
      const head=document.createElement("div");
      head.className="pg-code-head";
      const langSpan=document.createElement("span");
      langSpan.className="pg-code-lang";
      langSpan.append(makeSvgIcon("#i-file"),document.createTextNode(safeLang));
      const copyBtn=makePlaygroundCopyBtn(()=>codeText);
      head.append(langSpan,copyBtn);
      const pre=document.createElement("pre");
      pre.className="pg-code-pre ltr-val";
      const code=document.createElement("code");
      highlightCodeDom(code,codeText,safeLang);
      pre.append(code);
      wrap.append(head,pre);
      container.append(wrap);
      continue;
    }
    if(!line.trim()){i+=1;continue;}
    // Horizontal rule
    if(/^\s*(?:---+|\*\*\*+)\s*$/.test(line)){
      container.append(document.createElement("hr"));
      i+=1;
      continue;
    }
    // Heading (#..####)
    const hMatch=line.match(/^(#{1,4})\s+(.+)$/);
    if(hMatch){
      const lvl=Math.min(5,hMatch[1].length+2);
      const h=document.createElement(`h${lvl}`);
      appendInlineMarkdownDom(h,hMatch[2].trim());
      container.append(h);
      i+=1;
      continue;
    }
    // Blockquote
    if(/^\s*>/.test(line)){
      const qLines=[];
      while(i<lines.length&&/^\s*>/.test(lines[i])){
        qLines.push(lines[i].replace(/^\s*>\s?/,""));
        i+=1;
      }
      const bq=document.createElement("blockquote");
      for(let q=0;q<qLines.length;q++){
        if(q>0)bq.append(document.createElement("br"));
        appendInlineMarkdownDom(bq,qLines[q]);
      }
      container.append(bq);
      continue;
    }
    // Markdown table
    if(line.includes("|")&&i+1<lines.length&&/^\s*\|?[\s:-]+\|[\s|:-]*$/.test(lines[i+1])){
      const splitRow=(r)=>r.trim().replace(/^\||\|$/g,"").split("|").map(c=>c.trim());
      const headers=splitRow(line);
      i+=2;
      const bodyRows=[];
      while(i<lines.length&&lines[i].includes("|")&&lines[i].trim()){
        bodyRows.push(splitRow(lines[i]));
        i+=1;
      }
      const tWrap=document.createElement("div");
      tWrap.className="pg-table-wrap";
      const tbl=document.createElement("table");
      tbl.className="pg-table";
      const thead=document.createElement("thead");
      const htr=document.createElement("tr");
      for(const hCell of headers){
        const th=document.createElement("th");
        appendInlineMarkdownDom(th,hCell);
        htr.append(th);
      }
      thead.append(htr);
      tbl.append(thead);
      const tbody=document.createElement("tbody");
      for(const rCells of bodyRows){
        const tr=document.createElement("tr");
        for(let c=0;c<headers.length;c++){
          const td=document.createElement("td");
          appendInlineMarkdownDom(td,rCells[c]||"");
          tr.append(td);
        }
        tbody.append(tr);
      }
      tbl.append(tbody);
      tWrap.append(tbl);
      container.append(tWrap);
      continue;
    }
    // Unordered list
    if(/^\s*[-*+]\s+/.test(line)){
      const ul=document.createElement("ul");
      while(i<lines.length&&/^\s*[-*+]\s+/.test(lines[i])){
        const li=document.createElement("li");
        appendInlineMarkdownDom(li,lines[i].replace(/^\s*[-*+]\s+/,""));
        ul.append(li);
        i+=1;
      }
      container.append(ul);
      continue;
    }
    // Ordered list
    if(/^\s*\d+[.)]\s+/.test(line)){
      const ol=document.createElement("ol");
      while(i<lines.length&&/^\s*\d+[.)]\s+/.test(lines[i])){
        const li=document.createElement("li");
        appendInlineMarkdownDom(li,lines[i].replace(/^\s*\d+[.)]\s+/,""));
        ol.append(li);
        i+=1;
      }
      container.append(ol);
      continue;
    }
    // Paragraph
    const pLines=[];
    while(i<lines.length&&lines[i].trim()&&!/^\s*```/.test(lines[i])&&!/^#{1,4}\s+/.test(lines[i])&&!/^\s*>/.test(lines[i])&&!/^\s*[-*+]\s+/.test(lines[i])&&!/^\s*\d+[.)]\s+/.test(lines[i])&&!/^\s*(?:---+|\*\*\*+)\s*$/.test(lines[i])){
      pLines.push(lines[i]);
      i+=1;
    }
    const p=document.createElement("p");
    for(let k=0;k<pLines.length;k++){
      if(k>0)p.append(document.createElement("br"));
      appendInlineMarkdownDom(p,pLines[k]);
    }
    container.append(p);
  }
}
function estimateTokensApprox(text){
  const len=String(text||"").trim().length;
  return len?Math.max(1,Math.round(len/4)):0;
}
function updateAssistantFooterDom(footEl, msg){
  footEl.replaceChildren();
  const metrics=document.createElement("div");
  metrics.className="pg-metrics ltr-val";
  if(msg.streaming){
    const live=document.createElement("span");
    live.className="pg-live-pill";
    live.textContent=t("generatingLive");
    metrics.append(live);
  }else if(msg.error&&!msg.content){
    const errPill=document.createElement("span");
    errPill.className="pg-error-pill";
    errPill.textContent=t("errorBadge");
    metrics.append(errPill);
  }else{
    metrics.append(makeSvgIcon("#i-bolt"));
    const speed=Number(msg.speed||0);
    const tokens=Number(msg.tokens||0);
    const elapsed=Number(msg.elapsedSec||0);
    const b=document.createElement("b");
    b.textContent=`${speed.toFixed(1)} tok/s`;
    metrics.append(b);
    if(tokens>0){
      const sep1=document.createElement("span");sep1.className="pg-metrics-sep";sep1.textContent="·";
      const tk=document.createElement("span");tk.textContent=`${tokens.toLocaleString()} ${t("tokensWord")}`;
      metrics.append(sep1,tk);
    }
    if(elapsed>0){
      const sep2=document.createElement("span");sep2.className="pg-metrics-sep";sep2.textContent="·";
      const el=document.createElement("span");el.textContent=`${elapsed.toFixed(1)}s`;
      metrics.append(sep2,el);
    }
    if(msg.stopped){
      const stopPill=document.createElement("span");
      stopPill.className="pg-stopped-pill";
      stopPill.textContent=t("stoppedBadge");
      metrics.append(stopPill);
    }
    if(msg.error){
      const errPill=document.createElement("span");
      errPill.className="pg-error-pill";
      errPill.textContent=t("errorBadge");
      metrics.append(errPill);
    }
  }
  footEl.append(metrics);
  if(msg.content){
    footEl.append(makePlaygroundCopyBtn(()=>msg.content));
  }
}
function setPlaygroundAttachError(message=""){
  const el=$("playground-attach-error");
  if(!el)return;
  const txt=String(message||"").trim();
  el.textContent=txt;
  el.hidden=!txt;
}
function estimateDataUrlBytes(dataUrl){
  const idx=String(dataUrl||"").indexOf(",");
  if(idx===-1)return 0;
  const b64=dataUrl.slice(idx+1).replace(/\s+/g,"");
  const pad=b64.endsWith("==")?2:(b64.endsWith("=")?1:0);
  return Math.max(0,Math.floor((b64.length*3)/4)-pad);
}
function readFileAsDataUrl(file){
  return new Promise((resolve,reject)=>{
    const reader=new FileReader();
    reader.onload=()=>resolve(String(reader.result||""));
    reader.onerror=()=>reject(new Error(t("pgAttachReadError")));
    reader.readAsDataURL(file);
  });
}
function loadImageElement(dataUrl){
  return new Promise((resolve,reject)=>{
    const img=new Image();
    img.onload=()=>resolve(img);
    img.onerror=()=>reject(new Error(t("pgAttachReadError")));
    img.src=dataUrl;
  });
}
async function processPlaygroundImageFile(file){
  const mime=String(file?.type||"").toLowerCase();
  if(!PG_ALLOWED_IMAGE_TYPES.has(mime)){
    throw new Error(t("pgAttachBadType"));
  }
  const origUrl=await readFileAsDataUrl(file);
  const img=await loadImageElement(origUrl);
  const natW=img.naturalWidth||img.width||0;
  const natH=img.naturalHeight||img.height||0;
  const origBytes=estimateDataUrlBytes(origUrl)||Number(file?.size||0);
  let finalUrl=origUrl;
  let finalMime=mime;
  let finalW=natW;
  let finalH=natH;
  let finalBytes=origBytes;
  let downscaled=false;
  const needsResize=(natW>PG_MAX_IMAGE_DIM||natH>PG_MAX_IMAGE_DIM||origBytes>PG_DOWNSCALE_FILE_BYTES)&&natW>0&&natH>0;
  if(needsResize){
    const scale=Math.min(1,PG_MAX_IMAGE_DIM/Math.max(natW,natH));
    finalW=Math.max(1,Math.round(natW*scale));
    finalH=Math.max(1,Math.round(natH*scale));
    const canvas=document.createElement("canvas");
    canvas.width=finalW;
    canvas.height=finalH;
    const ctx=canvas.getContext("2d");
    if(ctx){
      ctx.fillStyle="#ffffff";
      ctx.fillRect(0,0,finalW,finalH);
      ctx.drawImage(img,0,0,finalW,finalH);
      const outMime="image/jpeg";
      let candidate=canvas.toDataURL(outMime,0.85);
      let candBytes=estimateDataUrlBytes(candidate);
      if(candBytes>PG_MAX_IMAGE_BYTES){
        candidate=canvas.toDataURL(outMime,0.65);
        candBytes=estimateDataUrlBytes(candidate);
      }
      if(candBytes>0&&(candBytes<origBytes||natW>PG_MAX_IMAGE_DIM||natH>PG_MAX_IMAGE_DIM)){
        finalUrl=candidate;
        finalMime=outMime;
        finalBytes=candBytes;
        downscaled=true;
      }
    }
  }
  if(finalBytes>PG_MAX_IMAGE_BYTES){
    throw new Error(t("pgAttachTooLarge"));
  }
  return {
    id:++playgroundAttachSeq,
    name:String(file?.name||"image").slice(0,120),
    dataUrl:finalUrl,
    mimeType:finalMime,
    sizeBytes:finalBytes,
    width:finalW,
    height:finalH,
    origWidth:natW,
    origHeight:natH,
    downscaled,
  };
}
function renderPlaygroundPendingImages(){
  const strip=$("playground-attachments-preview");
  if(!strip)return;
  strip.replaceChildren();
  const has=playgroundPendingImages.length>0;
  strip.hidden=!has;
  for(const item of playgroundPendingImages){
    const card=document.createElement("div");
    card.className="pg-attach-card";
    card.dataset.attachId=String(item.id);
    const thumb=document.createElement("img");
    thumb.className="pg-attach-thumb";
    thumb.src=item.dataUrl;
    thumb.alt=item.name||t("pgAttachedImagesLabel");
    const info=document.createElement("div");
    info.className="pg-attach-meta";
    const nameEl=document.createElement("b");
    nameEl.className="ltr-val ellipsis";
    nameEl.textContent=item.name;
    const subRow=document.createElement("div");
    subRow.className="pg-attach-sub";
    const dims=item.width&&item.height?`${item.width}×${item.height}`:"";
    const sz=formatFileSize(item.sizeBytes);
    const spec=document.createElement("small");
    spec.className="ltr-val";
    spec.textContent=[dims,sz].filter(Boolean).join(" · ");
    subRow.append(spec);
    if(item.downscaled){
      const tag=document.createElement("span");
      tag.className="pg-attach-resized-tag";
      tag.textContent=t("pgAttachDownscaled");
      subRow.append(tag);
    }
    info.append(nameEl,subRow);
    const removeBtn=document.createElement("button");
    removeBtn.type="button";
    removeBtn.className="pg-attach-remove";
    removeBtn.dataset.removeAttachId=String(item.id);
    removeBtn.append(makeSvgIcon("#i-x"),document.createTextNode(t("pgRemoveImage")));
    removeBtn.addEventListener("click",()=>{
      playgroundPendingImages=playgroundPendingImages.filter(p=>p.id!==item.id);
      setPlaygroundAttachError("");
      renderPlaygroundPendingImages();
      syncPlaygroundSendButton();
    });
    card.append(thumb,info,removeBtn);
    strip.append(card);
  }
}
async function handlePlaygroundImageFiles(fileList){
  const files=Array.from(fileList||[]);
  if(!files.length)return;
  const s=currentSessionState||{};
  const mode=derivePlaygroundMode(s);
  if(mode!=="ready"||s.vision!==true){
    setPlaygroundAttachError(mode==="ready"?t("pgAttachDisabledTextOnly"):t("pgAttachDisabledNoSession"));
    return;
  }
  setPlaygroundAttachError("");
  for(const file of files){
    if(playgroundPendingImages.length>=PG_MAX_ATTACH_IMAGES){
      setPlaygroundAttachError(t("pgAttachTooMany"));
      break;
    }
    try{
      const processed=await processPlaygroundImageFile(file);
      playgroundPendingImages.push(processed);
    }catch(err){
      setPlaygroundAttachError(err?.message||t("pgAttachReadError"));
    }
  }
  renderPlaygroundPendingImages();
  syncPlaygroundSendButton();
}
function renderPlaygroundMessages(){
  const list=$("playground-messages");
  const wrap=$("playground-messages-wrap");
  if(!list)return;
  list.replaceChildren();
  const hasMessages=playgroundMessages.length>0;
  list.hidden=!hasMessages;
  for(const msg of playgroundMessages){
    if(msg.role==="user"){
      const row=document.createElement("div");
      row.className="pg-msg-user";
      row.dataset.msgId=String(msg.id);
      const bubble=document.createElement("div");
      bubble.className="pg-user-bubble";
      if(Array.isArray(msg.images)&&msg.images.length){
        const imgGrid=document.createElement("div");
        imgGrid.className="pg-user-images";
        for(const img of msg.images){
          const el=document.createElement("img");
          el.className="pg-user-image";
          el.src=img.dataUrl;
          el.alt=img.name||t("pgAttachedImagesLabel");
          imgGrid.append(el);
        }
        bubble.append(imgGrid);
      }
      if(msg.content){
        const textSpan=document.createElement("div");
        textSpan.className="pg-user-text";
        textSpan.textContent=msg.content;
        bubble.append(textSpan);
      }
      const meta=document.createElement("div");
      meta.className="pg-user-meta";
      const tm=document.createElement("span");
      tm.className="ltr-val";
      tm.textContent=playgroundFormatClock(msg.ts);
      const badge=document.createElement("span");
      badge.className="pg-user-badge";
      badge.textContent=t("youBadge");
      meta.append(tm,badge);
      row.append(bubble,meta);
      list.append(row);
    }else{
      const row=document.createElement("div");
      row.className="pg-msg-assistant";
      row.dataset.msgId=String(msg.id);
      const avatar=document.createElement("div");
      avatar.className="pg-bot-avatar";
      avatar.setAttribute("aria-hidden","true");
      const svgNS="http://www.w3.org/2000/svg";
      const svg=document.createElementNS(svgNS,"svg");
      svg.setAttribute("viewBox","0 0 40 40");
      const use=document.createElementNS(svgNS,"use");
      use.setAttribute("href","#i-logo");
      svg.append(use);
      avatar.append(svg);
      const body=document.createElement("div");
      body.className="pg-bot-body";
      const head=document.createElement("div");
      head.className="pg-bot-head";
      const name=document.createElement("span");
      name.className="pg-bot-name";
      name.textContent="LocalColab";
      head.append(name);
      if(msg.model){
        const sep=document.createElement("span");sep.className="pg-bot-sep";sep.textContent="•";
        const mdl=document.createElement("span");mdl.className="pg-bot-model ltr-val";mdl.textContent=msg.model;
        head.append(sep,mdl);
      }
      const tm=document.createElement("span");
      tm.className="pg-bot-time ltr-val";
      tm.textContent=playgroundFormatClock(msg.ts);
      head.append(tm);
      const prose=document.createElement("div");
      prose.className="pg-prose";
      prose.dataset.proseFor=String(msg.id);
      renderMarkdownDom(prose,msg.content);
      body.append(head,prose);
      if(msg.error){
        const errP=document.createElement("p");
        errP.className="pg-msg-error";
        errP.textContent=msg.error;
        body.append(errP);
      }
      const foot=document.createElement("div");
      foot.className="pg-bot-foot";
      foot.dataset.footFor=String(msg.id);
      updateAssistantFooterDom(foot,msg);
      body.append(foot);
      row.append(avatar,body);
      list.append(row);
    }
  }
  if(wrap&&hasMessages){
    wrap.scrollTop=wrap.scrollHeight;
  }
}
function autoResizePlaygroundInput(){
  const input=$("playground-input");
  if(!input)return;
  input.style.height="auto";
  input.style.height=`${Math.min(180,Math.max(46,input.scrollHeight))}px`;
}
function syncPlaygroundSendButton(){
  const sendBtn=$("playground-send");
  const stopBtn=$("playground-stop");
  const input=$("playground-input");
  const s=currentSessionState||{};
  const mode=derivePlaygroundMode(s);
  const ready=mode==="ready";
  const isVision=ready&&s.vision===true;
  if(stopBtn)stopBtn.hidden=!playgroundStreaming;
  if(sendBtn){
    sendBtn.hidden=playgroundStreaming;
    const hasText=!!(input?.value||"").trim();
    const hasImages=playgroundPendingImages.length>0&&isVision;
    sendBtn.disabled=!ready||playgroundStreaming||!(hasText||hasImages);
  }
}
function renderPlaygroundState(data){
  const s=(data&&data.session)?data.session:(currentSessionState||{});
  if(s.status==="running"||s.status==="reconnecting"||STARTING_STATES.has(s.status)){
    playgroundHadActiveSession=true;
  }
  const mode=derivePlaygroundMode(s);
  const ready=mode==="ready";
  const modelShort=playgroundShortModelName(s);
  const gpuTier=resolveClientGpuTier(s.gpu,s.gpu_name)||String(s.gpu||"").trim().toUpperCase();
  const statusPill=$("playground-status-pill");
  const statusWord=$("playground-status-state");
  const statusDetail=$("playground-status-detail");
  const statusSep=$("playground-status-sep");
  if(statusPill){
    const pillClass=mode==="ready"?"status-running":mode==="starting"?"status-starting":mode==="reconnecting"?"status-reconnecting":mode==="stopped"?"status-error":"status-idle";
    statusPill.className=`status-pill playground-status-pill ${pillClass}`;
  }
  if(statusWord){
    const wordMap={ready:"pgStateReady",no_session:"pgStateNoSession",starting:"pgStateStarting",reconnecting:"pgStateReconnecting",stopped:"pgStateStopped"};
    statusWord.textContent=t(wordMap[mode]||"pgStateNoSession");
  }
  if(statusDetail){
    if(ready){
      const parts=[modelShort,gpuTier].filter(Boolean);
      statusDetail.textContent=parts.join(" · ");
      statusDetail.hidden=!parts.length;
      if(statusSep)statusSep.hidden=!parts.length;
    }else if(mode==="starting"){
      const pct=Math.max(0,Math.min(100,Number(s.progress||0)));
      statusDetail.textContent=`${pct}%`;
      statusDetail.hidden=false;
      if(statusSep)statusSep.hidden=false;
    }else{
      statusDetail.textContent="";
      statusDetail.hidden=true;
      if(statusSep)statusSep.hidden=true;
    }
  }
  const chipText=$("playground-model-chip-text");
  if(chipText)chipText.textContent=modelShort||t("noModelShort");
  const isVisionReady=ready&&s.vision===true;
  setVisionBadgeState($("playground-model-vision"),isVisionReady,s.mmproj_filename?{filename:s.mmproj_filename,size_bytes:s.mmproj_size_bytes}:null);
  const attachBtn=$("playground-attach-btn");
  const attachReason=$("playground-attach-reason");
  if(attachBtn)attachBtn.disabled=!isVisionReady||playgroundStreaming;
  if(attachReason){
    if(isVisionReady){
      attachReason.textContent="";
      attachReason.hidden=true;
    }else{
      attachReason.hidden=false;
      if(ready)attachReason.textContent=t("pgAttachDisabledTextOnly");
      else if(mode==="starting")attachReason.textContent=t("pgAttachDisabledStarting");
      else if(mode==="reconnecting")attachReason.textContent=t("pgAttachDisabledReconnecting");
      else if(mode==="stopped")attachReason.textContent=t("pgAttachDisabledStopped");
      else attachReason.textContent=t("pgAttachDisabledNoSession");
    }
  }
  renderPlaygroundPendingImages();
  const composer=$("playground-composer");
  const input=$("playground-input");
  const hint=$("playground-composer-hint");
  if(composer){
    composer.classList.toggle("is-ready",ready);
    composer.classList.toggle("is-disabled",!ready);
  }
  if(input)input.disabled=!ready;
  if(hint){
    if(playgroundStreaming)hint.textContent=t("pgReasonStreaming");
    else if(ready)hint.textContent=t("pgReasonReady");
    else if(mode==="starting"){
      const pct=Math.max(0,Math.min(100,Number(s.progress||0)));
      hint.textContent=`${t("pgReasonStarting")} (${pct}%)`;
    }else if(mode==="reconnecting")hint.textContent=t("pgReasonReconnecting");
    else if(mode==="stopped")hint.textContent=t("pgReasonStopped");
    else hint.textContent=t("pgReasonNoSession");
  }
  const hasMessages=playgroundMessages.length>0;
  const empty=$("playground-empty-state");
  const msgList=$("playground-messages");
  const banner=$("playground-state-banner");
  if(empty){
    empty.hidden=hasMessages;
    if(!hasMessages){
      const eIcon=$("playground-empty-icon");
      const eTitle=$("playground-empty-title");
      const eText=$("playground-empty-text");
      const eMeter=$("playground-empty-meter");
      const eFill=$("playground-empty-fill");
      const ePct=$("playground-empty-pct");
      const eActions=$("playground-empty-actions");
      const eCtaLbl=$("playground-empty-cta-label");
      const eCta=$("playground-empty-cta");
      const starters=$("playground-starters");
      if(mode==="ready"){
        if(eIcon)eIcon.setAttribute("href","#i-sparkle");
        if(eTitle)eTitle.textContent=t("pgEmptyReadyTitle");
        if(eText)eText.textContent=t("pgEmptyReadySub");
        if(eMeter)eMeter.hidden=true;
        if(eActions)eActions.hidden=true;
        if(starters)starters.hidden=false;
      }else if(mode==="starting"){
        const pct=Math.max(0,Math.min(100,Number(s.progress||0)));
        if(eIcon)eIcon.setAttribute("href","#i-clock");
        if(eTitle)eTitle.textContent=t("pgEmptyStartingTitle");
        if(eText)eText.textContent=s.message||t("pgReasonStarting");
        if(eMeter)eMeter.hidden=false;
        if(eFill)eFill.style.width=`${pct}%`;
        if(ePct)ePct.textContent=`${pct}%`;
        if(eActions)eActions.hidden=false;
        if(eCtaLbl)eCtaLbl.textContent=t("viewSessionBtn");
        if(eCta)eCta.dataset.targetTab="session";
        if(starters)starters.hidden=true;
      }else if(mode==="reconnecting"){
        if(eIcon)eIcon.setAttribute("href","#i-refresh");
        if(eTitle)eTitle.textContent=t("pgEmptyReconnectingTitle");
        if(eText)eText.textContent=t("pgEmptyReconnectingSub");
        if(eMeter)eMeter.hidden=true;
        if(eActions)eActions.hidden=false;
        if(eCtaLbl)eCtaLbl.textContent=t("viewSessionBtn");
        if(eCta)eCta.dataset.targetTab="session";
        if(starters)starters.hidden=true;
      }else if(mode==="stopped"){
        if(eIcon)eIcon.setAttribute("href","#i-alert");
        if(eTitle)eTitle.textContent=t("pgEmptyStoppedTitle");
        if(eText)eText.textContent=s.message&&s.status==="error"?s.message:t("pgEmptyStoppedSub");
        if(eMeter)eMeter.hidden=true;
        if(eActions)eActions.hidden=false;
        if(eCtaLbl)eCtaLbl.textContent=t("viewSessionBtn");
        if(eCta)eCta.dataset.targetTab="session";
        if(starters)starters.hidden=true;
      }else{
        if(eIcon)eIcon.setAttribute("href","#i-flask");
        if(eTitle)eTitle.textContent=t("pgEmptyNoSessionTitle");
        if(eText)eText.textContent=t("pgEmptyNoSessionSub");
        if(eMeter)eMeter.hidden=true;
        if(eActions)eActions.hidden=false;
        if(eCtaLbl)eCtaLbl.textContent=t("chooseModelBtn");
        if(eCta)eCta.dataset.targetTab="model";
        if(starters)starters.hidden=true;
      }
    }
  }
  if(msgList)msgList.hidden=!hasMessages;
  if(banner){
    const showBanner=hasMessages&&!ready;
    banner.hidden=!showBanner;
    if(showBanner){
      const bTitle=$("playground-banner-title");
      const bText=$("playground-banner-text");
      const bCta=$("playground-banner-cta");
      if(mode==="reconnecting"){
        if(bTitle)bTitle.textContent=t("pgEmptyReconnectingTitle");
        if(bText)bText.textContent=t("pgReasonReconnecting");
        if(bCta){bCta.textContent=t("viewSessionBtn");bCta.dataset.targetTab="session";}
      }else if(mode==="starting"){
        if(bTitle)bTitle.textContent=t("pgEmptyStartingTitle");
        if(bText)bText.textContent=t("pgReasonStarting");
        if(bCta){bCta.textContent=t("viewSessionBtn");bCta.dataset.targetTab="session";}
      }else if(mode==="stopped"){
        if(bTitle)bTitle.textContent=t("pgEmptyStoppedTitle");
        if(bText)bText.textContent=t("pgReasonStopped");
        if(bCta){bCta.textContent=t("viewSessionBtn");bCta.dataset.targetTab="session";}
      }else{
        if(bTitle)bTitle.textContent=t("pgEmptyNoSessionTitle");
        if(bText)bText.textContent=t("pgReasonNoSession");
        if(bCta){bCta.textContent=t("chooseModelBtn");bCta.dataset.targetTab="model";}
      }
    }
  }
  if(hasMessages)renderPlaygroundMessages();
  syncPlaygroundSendButton();
}
function stopPlaygroundGeneration(){
  if(playgroundAbortController){
    playgroundAbortController.abort();
  }
}
function resetPlaygroundChat(){
  if(playgroundAbortController){
    playgroundAbortController.abort();
    playgroundAbortController=null;
  }
  playgroundStreaming=false;
  playgroundMessages=[];
  playgroundPendingImages=[];
  setPlaygroundAttachError("");
  const imgInput=$("playground-image-input");
  if(imgInput)imgInput.value="";
  renderPlaygroundPendingImages();
  const list=$("playground-messages");
  if(list)list.replaceChildren();
  const input=$("playground-input");
  if(input){input.value="";autoResizePlaygroundInput();}
  renderPlaygroundState(lastStateData||{session:currentSessionState});
}
async function sendPlaygroundMessage(textOverride=null){
  const input=$("playground-input");
  const s=currentSessionState||{};
  const mode=derivePlaygroundMode(s);
  if(mode!=="ready"||playgroundStreaming)return;
  const isVision=s.vision===true;
  const content=String(textOverride!==null?textOverride:(input?.value||"")).trim();
  const pendingImgs=(textOverride===null&&isVision)?[...playgroundPendingImages]:[];
  if(!content&&!pendingImgs.length)return;
  if(input){input.value="";autoResizePlaygroundInput();}
  if(pendingImgs.length){
    playgroundPendingImages=[];
    setPlaygroundAttachError("");
    const imgInput=$("playground-image-input");
    if(imgInput)imgInput.value="";
    renderPlaygroundPendingImages();
  }
  const modelShort=playgroundShortModelName(s)||"local-model";
  const userEntry={id:++playgroundMsgSeq,role:"user",content,ts:new Date().toISOString()};
  if(pendingImgs.length)userEntry.images=pendingImgs;
  playgroundMessages.push(userEntry);
  const payloadMessages=playgroundMessages
    .filter(m=>{
      if(m.role!=="user"&&m.role!=="assistant")return false;
      const hasTxt=typeof m.content==="string"&&m.content.length>0;
      const hasImg=Array.isArray(m.images)&&m.images.length>0;
      return hasTxt||hasImg;
    })
    .map(m=>{
      if(m.role==="user"&&Array.isArray(m.images)&&m.images.length>0){
        const parts=[];
        if(m.content)parts.push({type:"text",text:m.content});
        for(const img of m.images){
          parts.push({type:"image_url",image_url:{url:img.dataUrl}});
        }
        return {role:"user",content:parts};
      }
      return {role:m.role,content:m.content};
    });
  const assistantMsg={id:++playgroundMsgSeq,role:"assistant",model:modelShort,content:"",ts:new Date().toISOString(),streaming:true,stopped:false,error:"",tokens:0,speed:0,elapsedSec:0};
  playgroundMessages.push(assistantMsg);
  playgroundStreaming=true;
  const controller=new AbortController();
  playgroundAbortController=controller;
  renderPlaygroundState(lastStateData||{session:currentSessionState});
  const startedMs=performance.now();
  let capturedUsage=null;
  let capturedTimings=null;
  let sseBuffer="";
  const updateLiveAssistant=()=>{
    const prose=document.querySelector(`[data-prose-for="${assistantMsg.id}"]`);
    if(prose)renderMarkdownDom(prose,assistantMsg.content);
    const wrap=$("playground-messages-wrap");
    if(wrap)wrap.scrollTop=wrap.scrollHeight;
  };
  const processSseLine=(rawLine)=>{
    const line=rawLine.trim();
    if(!line.startsWith("data:"))return;
    const dataStr=line.slice(5).trim();
    if(!dataStr||dataStr==="[DONE]")return;
    let parsed;
    try{parsed=JSON.parse(dataStr);}catch{return;}
    if(!parsed||typeof parsed!=="object")return;
    if(parsed.error){
      assistantMsg.error=typeof parsed.error==="string"?parsed.error:(parsed.error.message||"Model server error.");
      return;
    }
    if(parsed.usage&&typeof parsed.usage==="object")capturedUsage=parsed.usage;
    if(parsed.timings&&typeof parsed.timings==="object")capturedTimings=parsed.timings;
    const delta=parsed.choices?.[0]?.delta?.content;
    if(typeof delta==="string"&&delta.length){
      assistantMsg.content+=delta;
      updateLiveAssistant();
    }else if(typeof parsed.choices?.[0]?.message?.content==="string"&&!assistantMsg.content){
      assistantMsg.content=parsed.choices[0].message.content;
      updateLiveAssistant();
    }
  };
  try{
    const res=await fetch("/api/playground/chat",{
      method:"POST",
      credentials:"same-origin",
      signal:controller.signal,
      headers:{"Content-Type":"application/json","X-LocalColab-Request":"1"},
      body:JSON.stringify({messages:payloadMessages,stream:true}),
    });
    if(!res.ok){
      let errData={};
      try{errData=await res.json();}catch{}
      if(res.status===401&&errData.detail?.code==="admin_auth_required"){showUnlock();}
      assistantMsg.error=errData.detail?.message||errData.detail||errData.error?.message||`Request failed (${res.status})`;
      return;
    }
    const ct=String(res.headers.get("content-type")||"").toLowerCase();
    if(!ct.includes("text/event-stream")||!res.body){
      const json=await res.json();
      if(json?.usage)capturedUsage=json.usage;
      if(json?.timings)capturedTimings=json.timings;
      const text=json?.choices?.[0]?.message?.content||"";
      assistantMsg.content=typeof text==="string"?text:"";
    }else{
      const reader=res.body.getReader();
      const decoder=new TextDecoder("utf-8");
      while(true){
        const {done,value}=await reader.read();
        if(done)break;
        sseBuffer+=decoder.decode(value,{stream:true});
        let nl=sseBuffer.indexOf("\n");
        while(nl!==-1){
          const line=sseBuffer.slice(0,nl);
          sseBuffer=sseBuffer.slice(nl+1);
          processSseLine(line);
          nl=sseBuffer.indexOf("\n");
        }
      }
      sseBuffer+=decoder.decode();
      if(sseBuffer.trim())processSseLine(sseBuffer);
    }
    if(!assistantMsg.content&&!assistantMsg.error&&!assistantMsg.stopped){
      assistantMsg.error=t("pgEmptyStreamError");
    }
  }catch(err){
    if(err&&err.name==="AbortError"){
      assistantMsg.stopped=true;
    }else{
      assistantMsg.error=err?.message||"Connection lost.";
    }
  }finally{
    const elapsedSec=Math.max(0.05,(performance.now()-startedMs)/1000);
    assistantMsg.streaming=false;
    assistantMsg.elapsedSec=elapsedSec;
    const compTok=Number(capturedUsage?.completion_tokens??capturedTimings?.predicted_n??0);
    assistantMsg.tokens=compTok>0?compTok:estimateTokensApprox(assistantMsg.content);
    const srvTps=Number(capturedTimings?.predicted_per_second??0);
    assistantMsg.speed=srvTps>0?srvTps:(assistantMsg.tokens>0?assistantMsg.tokens/elapsedSec:0);
    playgroundStreaming=false;
    if(playgroundAbortController===controller)playgroundAbortController=null;
    renderPlaygroundState(lastStateData||{session:currentSessionState});
    if(mode==="ready"&&$("playground-input")&&!$("playground-input").disabled){
      $("playground-input").focus();
    }
  }
}

$("lang-toggle").onclick=()=>{const next=currentLang==="en"?"ar":"en";applyLanguage(next);updateSettings({language:next});};$("theme-toggle").onclick=()=>{const next=document.documentElement.dataset.theme==="dark"?"light":"dark";applyTheme(next);updateSettings({theme:next});};
if($("language-select"))$("language-select").onchange=e=>{applyLanguage(e.target.value);updateSettings({language:e.target.value});};
if($("theme-select"))$("theme-select").onchange=e=>{applyTheme(e.target.value);updateSettings({theme:e.target.value});};
document.querySelectorAll("[data-settings-theme]").forEach(btn=>btn.addEventListener("click",()=>{
  const next=btn.dataset.settingsTheme==="light"?"light":"dark";
  applyTheme(next);
  updateSettings({theme:next});
}));
document.querySelectorAll("[data-settings-lang]").forEach(btn=>btn.addEventListener("click",()=>{
  const next=btn.dataset.settingsLang==="ar"?"ar":"en";
  applyLanguage(next);
  updateSettings({language:next});
}));
if($("settings-auth-start"))$("settings-auth-start").onclick=startAuth;
if($("settings-auth-signout"))$("settings-auth-signout").onclick=signOutAuth;
if($("auth-v1-confirm"))$("auth-v1-confirm").onclick=confirmCliV1Migration;
if($("auth-v1-disable"))$("auth-v1-disable").onclick=disableCliV1Migration;
if($("settings-v1-confirm"))$("settings-v1-confirm").onclick=confirmCliV1Migration;
if($("settings-v1-disable"))$("settings-v1-disable").onclick=disableCliV1Migration;
if($("settings-auth-submit"))$("settings-auth-submit").onclick=()=>{
  const v=($("settings-auth-code")?.value||"").trim();
  if(v&&$("auth-code"))$("auth-code").value=v;
  submitAuthCode(false);
};
if($("settings-auth-code")){
  $("settings-auth-code").addEventListener("input",()=>{lastAutoSubmittedCode="";if($("auth-code"))$("auth-code").value=$("settings-auth-code").value;});
  $("settings-auth-code").addEventListener("paste",()=>{clearTimeout(pasteVerifyTimer);pasteVerifyTimer=setTimeout(()=>{if($("auth-code"))$("auth-code").value=$("settings-auth-code").value;submitAuthCode(true);},250);});
}
if($("settings-gpu-selection"))$("settings-gpu-selection").onchange=e=>{
  const v=e.target.value;
  if($("gpu-selection"))$("gpu-selection").value=v;
  updateGpuFallbackHints(v);
  updateSettings({gpu_selection:v});
  updateVramWarning();
  loadRecommendations(v);
};
if($("settings-context-size"))$("settings-context-size").onchange=e=>{
  const v=e.target.value;
  if($("context-size"))$("context-size").value=v;
  markPresetCustom({context_size:v});
};
if($("settings-parallel-requests"))$("settings-parallel-requests").onchange=e=>{
  const v=e.target.value;
  if($("parallel-requests"))$("parallel-requests").value=v;
  markPresetCustom({parallel_requests:v});
};
if($("settings-prompt-caching"))$("settings-prompt-caching").onchange=e=>{
  const on=!!e.target.checked;
  if($("prompt-caching"))$("prompt-caching").checked=on;
  if($("session-prompt-caching"))$("session-prompt-caching").checked=on;
  syncToggleStates();
  markPresetCustom({prompt_caching:on});
};
function setQuotaProjectError(msg=""){
  const el=$("settings-gcp-quota-project-error");
  if(!el)return;
  el.hidden=!msg;
  el.textContent=msg;
}
async function saveGcpQuotaProject(){
  const inp=$("settings-gcp-quota-project");
  if(!inp)return;
  const val=String(inp.value||"").trim();
  setQuotaProjectError("");
  try{
    const res=await api("/api/settings",{method:"PATCH",body:JSON.stringify({gcp_quota_project:val})});
    if(lastStateData){lastStateData.settings={...(lastStateData.settings||{}),...(res?.settings||{gcp_quota_project:val})};}
    if(res?.settings?.gcp_quota_project!==undefined)inp.value=res.settings.gcp_quota_project;
    notify(t("saved"),"success");
  }catch(e){
    setQuotaProjectError(e.message||"Invalid GCP quota project ID.");
    notify(e.message||"Invalid GCP quota project ID.","error");
  }
}
if($("settings-use-public-api"))$("settings-use-public-api").onchange=async e=>{
  const enabled=!!e.target.checked;
  syncToggleStates();
  const pubGuide=$("settings-public-api-guide");
  if(pubGuide)pubGuide.classList.toggle("is-active",enabled);
  const scopeWarn=$("settings-public-api-scope-warn");
  if(scopeWarn)scopeWarn.hidden=!(enabled&&lastStateData?.auth?.has_colaboratory_scope===false);
  await updateSettings({use_colab_public_api:enabled});
};
if($("settings-gcp-quota-project-save"))$("settings-gcp-quota-project-save").onclick=saveGcpQuotaProject;
if($("settings-gcp-quota-project"))$("settings-gcp-quota-project").addEventListener("keydown",e=>{if(e.key==="Enter"){e.preventDefault();saveGcpQuotaProject();}});
if($("history-search"))$("history-search").addEventListener("input",e=>{historySearch=e.target.value||"";historyPage=1;renderHistory(historyEntries);});
if($("history-status-filter"))$("history-status-filter").addEventListener("change",e=>{historyStatusFilter=e.target.value||"all";historyPage=1;renderHistory(historyEntries);});
if($("history-sort-date"))$("history-sort-date").onclick=()=>{historySortDesc=!historySortDesc;renderHistory(historyEntries);};
if($("history-prev-page"))$("history-prev-page").onclick=()=>{if(historyPage>1){historyPage-=1;renderHistory(historyEntries);}};
if($("history-next-page"))$("history-next-page").onclick=()=>{historyPage+=1;renderHistory(historyEntries);};
$("drive-upload").onchange=e=>{syncToggleStates();updateSettings({upload_build_to_drive:e.target.checked});};
if($("idle-auto-stop-enabled"))$("idle-auto-stop-enabled").onchange=e=>{const enabled=e.target.checked;const minEl=$("idle-auto-stop-minutes");if(minEl)minEl.disabled=!enabled;syncToggleStates();updateSettings({idle_auto_stop_enabled:enabled,idle_auto_stop_minutes:Number(minEl?.value||30)});};
if($("idle-auto-stop-minutes"))$("idle-auto-stop-minutes").onchange=e=>{updateSettings({idle_auto_stop_minutes:Number(e.target.value)});};
$("gpu-selection").onchange=e=>{const v=e.target.value;if($("settings-gpu-selection"))$("settings-gpu-selection").value=v;updateGpuFallbackHints(v);updateSettings({gpu_selection:v});updateVramWarning();loadRecommendations(v);};
$("context-size").onchange=e=>{markPresetCustom({context_size:e.target.value});};
$("parallel-requests").onchange=e=>{markPresetCustom({parallel_requests:e.target.value});};
if($("prompt-caching"))$("prompt-caching").onchange=e=>{syncToggleStates();markPresetCustom({prompt_caching:e.target.checked});};
document.querySelectorAll("[data-preset]").forEach(btn=>btn.addEventListener("click",()=>applyUsagePreset(btn.dataset.preset)));
$("reveal-key").onclick=async()=>{try{if(!keyVisible){await ensureApiKey();}keyVisible=!keyVisible;renderKey();const lbl=$("reveal-key-label");if(lbl)lbl.textContent=keyVisible?t("hideKey"):t("revealKey");else $("reveal-key").textContent=keyVisible?t("hideKey"):t("revealKey");renderToolSnippet(activeToolSnippet);}catch(e){notify(e.message,"error");}};$("rotate-key").onclick=async()=>{if(!confirm(t("keyConfirm")))return;try{const d=await api("/api/key/rotate",{method:"POST"});apiKeyValue=d.api_key;keyVisible=true;renderKey();const lbl=$("reveal-key-label");if(lbl)lbl.textContent=t("hideKey");renderToolSnippet(activeToolSnippet);notify(t("keyRotated"),"success");}catch(e){notify(e.message,"error");}};
document.querySelectorAll("[data-copy]").forEach(b=>b.onclick=async()=>{try{const target=b.dataset.copy;const value=target==="api-key"?await ensureApiKey():$(target).textContent;await copyText(value,b);}catch(e){notify(e.message,"error");}});document.querySelectorAll("[data-copy-text]").forEach(b=>b.onclick=()=>copyText(b.dataset.copyText.replaceAll("\\n","\n"),b));
$("notif-mark-read").onclick=markAllNotificationsRead;
$("notif-clear").onclick=clearAllNotifications;
$("refresh-history").onclick=loadHistory;
if($("playground-new-chat"))$("playground-new-chat").onclick=resetPlaygroundChat;
if($("playground-attach-btn"))$("playground-attach-btn").onclick=()=>{
  const btn=$("playground-attach-btn");
  if(btn?.disabled)return;
  const inp=$("playground-image-input");
  if(inp){inp.value="";inp.click();}
};
if($("playground-image-input"))$("playground-image-input").addEventListener("change",async(ev)=>{
  await handlePlaygroundImageFiles(ev.target.files);
  ev.target.value="";
});
if($("playground-send"))$("playground-send").onclick=()=>sendPlaygroundMessage();
if($("playground-stop"))$("playground-stop").onclick=stopPlaygroundGeneration;
if($("playground-input")){
  $("playground-input").addEventListener("input",()=>{autoResizePlaygroundInput();syncPlaygroundSendButton();});
  $("playground-input").addEventListener("keydown",(ev)=>{
    if(ev.key==="Enter"&&!ev.shiftKey&&!ev.isComposing){
      ev.preventDefault();
      sendPlaygroundMessage();
    }
  });
}
if($("playground-empty-cta"))$("playground-empty-cta").onclick=(ev)=>{
  const tab=ev.currentTarget?.dataset?.targetTab||"model";
  showTab(tab);
};
if($("playground-banner-cta"))$("playground-banner-cta").onclick=(ev)=>{
  const tab=ev.currentTarget?.dataset?.targetTab||"session";
  showTab(tab);
};
document.querySelectorAll(".pg-starter-btn[data-starter]").forEach(btn=>btn.addEventListener("click",()=>{
  const prompt=btn.textContent.trim();
  if(prompt)sendPlaygroundMessage(prompt);
}));
document.querySelectorAll("[data-build-tier]").forEach(b=>b.onclick=()=>downloadBuild(b.dataset.buildTier));
$("admin-unlock-form").onsubmit=async(ev)=>{ev.preventDefault();const token=$("admin-token-input").value.trim();if(!token)return;try{await api("/api/ui/unlock",{method:"POST",body:JSON.stringify({token})});hideUnlock();const data=await api("/api/state");updateState(data);showAuthControls(data.auth||{});applyLanguage(data.settings?.language||"en");applyTheme(data.settings?.theme||"dark");connectEvents();loadHistory();loadNotifications();}catch(e){showUnlock(e.message||"Invalid admin token.");}};

showTab(tabFromHash(),false);
renderMetricsChart();
renderToolSnippet(activeToolSnippet);
updateLogCount();
(async()=>{try{const data=await api("/api/state");updateState(data);showAuthControls(data.auth||{});applyLanguage(data.settings?.language||"en");applyTheme(data.settings?.theme||"dark");loadHistory();loadNotifications();}catch(e){if(!uiLocked)appendLog(e.message,"error");}connectEvents();await refreshState();setInterval(refreshState,15000);setInterval(renderLiveSessionTimers,1000);setInterval(renderIdleBanner,1000);})();
