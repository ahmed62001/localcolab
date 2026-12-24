const $ = (id) => document.getElementById(id);
const translations = {
  en: {
    workspace:"WORKSPACE",dashboard:"Dashboard",authTab:"Authentication",authEyebrow:"AUTHENTICATION",model:"Model & session",connection:"Connection",historyTab:"History",notificationsTab:"Notifications",notificationsTitle:"Notifications.",notificationsSubtitle:"Persistent history of alerts, errors, and session updates.",noNotifications:"No notifications yet.",markAllRead:"Mark all read",clearNotifications:"Clear",historyTitle:"Session history.",historySubtitle:"Re-run past model configurations or safely terminate and delete records.",noHistory:"No past sessions yet.",runAgain:"Run again",terminateDelete:"Terminate & delete",terminateConfirm:"Stop any running Colab runtime for this session and delete the history record?",rerunStarted:"Re-running session configuration",historyDeleted:"History record deleted",refresh:"Refresh",settings:"Settings",localOnly:"Local access only",privateTunnel:"Private SSH · No public tunnel",disconnected:"Disconnected",overview:"OVERVIEW",dashTitle:"Your inference workspace.",dashSubtitle:"A private OpenAI-compatible endpoint, powered by a Colab GPU.",newSession:"New session",idleTitle:"Session is idle",idleText:"There have been no recent requests. LocalColab will never stop your Colab session automatically.",sessionStatus:"SESSION STATUS",gpuMemory:"GPU MEMORY",generationSpeed:"GENERATION SPEED",requests:"REQUESTS",tokensProcessed:"tokens processed",avgSpeed:"Recent average",activeSession:"ACTIVE SESSION",runtimeLogs:"Runtime logs",liveActivity:"LIVE ACTIVITY",copyLogs:"Copy logs",logsCopied:"Logs copied to clipboard",logsCopyFailed:"Could not copy logs.",noLogsToCopy:"No logs to copy.",clear:"Clear",noLogs:"Events and runtime messages will appear here.",quickRestart:"Quick restart",stopSession:"Stop session",gpu:"GPU",modelFile:"MODEL FILE",contextLabel:"CONTEXT",started:"STARTED",configure:"CONFIGURE",modelTitle:"Start a Colab session.",modelSubtitle:"Choose a public GGUF model from Hugging Face. The model downloads to Colab, not your device.",chooseModel:"Choose a model",chooseModelHelp:"Search Hugging Face or enter a repository ID.",searchHf:"SEARCH HUGGING FACE",search:"Search",selectedModel:"SELECTED MODEL",changeModel:"Change model",retry:"Retry",loadingFiles:"Loading GGUF files…",orEnterRepo:"OR ENTER REPOSITORY",repoId:"HUGGING FACE REPOSITORY ID",ggufFile:"GGUF FILE",loadFiles:"Load files ↗",selectRepoFirst:"Enter a repository and load its files",publicOnly:"Only public repositories are supported in v1. Choose one GGUF file.",startRuntime:"Start the runtime",runtimeHelp:"LocalColab automatically selects a GPU, quantization-aware setup and context.",autoGpu:"Automatic GPU selection",autoGpuHelp:"Tries supported Colab GPU options with fallbacks",autoParallel:"Automatic concurrency",autoParallelHelp:"Targets 4 requests; reduces to 2 or 1 before context",gpuOption:"GPU",gpuOptionHelp:"Auto tries T4 then L4; pick T4 or L4 to lock one tier",contextOption:"Context",contextOptionHelp:"Token window per session; larger values need more VRAM",parallelOption:"Parallel requests",parallelOptionHelp:"Concurrent requests (not context); AUTO scales to fit",notRecommended:"500k (not recommended)",startSession:"Start session",computeNotice:"Starting a session allocates Google Colab compute. It is never started during setup or testing.",sessionProgress:"SESSION PROGRESS",startupTimeline:"Startup timeline",waitingStart:"Waiting to start…",gpuProvision:"Provision GPU",buildRuntime:"Build / restore llama.cpp",downloadModel:"Download model to Colab",openTunnel:"Open private SSH tunnel",longOps:"GPU allocation, builds and downloads can take time. Progress and logs stay visible here.",connect:"CONNECT",connectionTitle:"Your local API endpoint.",connectionSubtitle:"Use these credentials in any OpenAI-compatible app running on this device.",endpoint:"ENDPOINT",apiCredentials:"API credentials",baseUrl:"BASE URL",modelId:"MODEL ID",apiKey:"API KEY",copy:"Copy",copied:"Copied",revealKey:"Show key",hideKey:"Hide key",rotateKey:"Rotate API key",tunnelStatus:"TUNNEL STATUS",authStatus:"COLAB AUTH",quickSetup:"QUICK SETUP",useWithTools:"Use with your tools",envHelp:"Add the Base URL and API key to your OpenAI-compatible client.",keepPrivate:"Keep this key private.",keepPrivateText:"It protects your local API. Do not share the URL or key with anyone.",preferences:"PREFERENCES",settingsTitle:"Settings & authentication.",settingsSubtitle:"Manage Colab access, local cache and interface preferences.",colabAuthentication:"Google Colab authentication",authHelp:"Use the official Colab CLI authorization flow. LocalColab never asks for your Google password or cookies.",storageErrorTitle:"Token storage error",signInColab:"Sign in with Google",withGoogleNotApp:"with google not with app",signOut:"Sign out",signOutConfirmActive:"A Colab session is currently running. Stop it before signing out so no runtime is orphaned?",signOutForceConfirm:"Could not confirm that your Colab session has stopped. A GPU runtime may still be running in Colab. Sign out anyway?",signedOutToast:"Signed out of Google Colab",authCodeLabel:"AUTHORIZATION CODE FROM GOOGLE",verifyCode:"Verify",authHint:"A browser-based code flow will appear here. Never paste your password, cookies, or session data.",buildCache:"llama.cpp build cache",cacheHelp:"Pinned builds download directly inside Colab by default. Your local Docker cache is used only as a fallback if the in-Colab download fails.",cacheLocation:"LOCAL CACHE",llamaBuildsTitle:"llama.cpp build",llamaBuildsHelp:"Optional: pre-download verified pinned builds for Colab T4 and L4 GPUs as an offline fallback.",buildDownloaded:"Downloaded",buildNotDownloaded:"Not downloaded",downloadBuild:"Download",redownloadBuild:"Re-download",downloadingBuild:"Downloading…",driveUpload:"Optional Google Drive copy",driveHelp:"After building, optionally copy the build archive to your Google Drive. This step can be skipped.",appearance:"Appearance",appearanceHelp:"Choose your preferred language and color theme.",language:"Language",theme:"Theme",aboutText:"Independent project. Not affiliated with or endorsed by Google. Personal, interactive use only; not for selling or sharing access.",footerNote:"Independent project · Personal use only",signedOut:"Signed out",authenticated:"Authenticated",notCached:"Not cached",cached:"Cached",ready:"Ready",error:"Error",running:"Running",stale:"Connection lost",provisioning:"Provisioning",working:"Working",connecting:"Connecting",reconnecting:"Reconnecting",stop:"Stop",searching:"Searching…",loading:"Loading…",copyDone:"Copied to clipboard",keyRotated:"API key rotated",saved:"Settings saved",modelSelectError:"Choose a repository and GGUF file first.",repoRequired:"Enter a valid Hugging Face repository ID.",filesLoaded:"GGUF files loaded",noGguf:"No GGUF files found in this public repository.",authStarted:"Official Colab sign-in started",enterAuthCode:"Enter the authorization code shown by Google.",codeSent:"Authorization code submitted",starting:"Session startup started",stopConfirm:"Stop the current Colab session? This releases the GPU runtime.",sessionStopped:"Session stopped",stopFailed:"Could not confirm session stop. Check runtime logs.",restartConfirm:"Restart the same model in a fresh Colab runtime?",keyConfirm:"Rotate the local API key? Existing clients will need the new key.",publicOnlyError:"Only public Hugging Face repositories are supported in v1.",usagePreset:"USAGE PRESET",presetCustomized:"Customized",presetAgent:"Agent / coding",presetAgentDesc:"Dynamic context · up to 2 slots, largest context per request · prompt cache on",presetChat:"Chat",presetChatDesc:"4 parallel slots · balanced context · prompt cache on",promptCachingOption:"Prompt caching",promptCachingHelp:"Reuse KV cache for shared prefixes; speeds up multi-turn and agent loops",recommendedModels:"RECOMMENDED FOR YOUR GPU",recAutoNote:"Showing T4-safe models until a GPU is allocated",recVerified:"Sizes verified",recCtxLabel:"ctx",recHeadroomLabel:"headroom",recSlotsLabel:"slots",recSlotLabel:"slot",elapsedTime:"ELAPSED",estComputeUnits:"EST. COMPUTE UNITS",costEstimateNote:"Rough est. range · Colab does not report exact units",roughEstSuffix:"rough est.",lastPromptLabel:"Last",promptShortLabel:"prompt",cachedShortLabel:"cached",idleAutoStopTitle:"Idle auto-stop",idleAutoStopHelp:"Off by default (warn only). When enabled, automatically stops the Colab session after N minutes idle with a visible countdown first.",idleAutoStopToggle:"Auto-stop when idle",idleAutoStopToggleHelp:"Uses the existing clean stop path and cancels on any new request",idleAutoStopMinutes:"Idle timeout",idleAutoStopBannerTitle:"Session idle — auto-stop countdown",idleAutoStopBannerText:"No recent requests. Auto-stopping when countdown ends — any new request cancels it.",presetSelected:"Selected",stateOn:"On",stateOff:"Off",useThisModel:"Use this model",modelSelected:"Selected",recLoading:"Loading recommended models…",recEmpty:"No curated models fit this GPU tier. Search Hugging Face or enter a repository below.",recError:"Could not load recommended models.",themeLight:"Light",themeDark:"Dark",langSwitchLabel:"العربية"
  },
  ar: {
    workspace:"مساحة العمل",dashboard:"لوحة التحكم",authTab:"المصادقة",authEyebrow:"المصادقة",model:"النموذج والجلسة",connection:"الاتصال",historyTab:"السجل",notificationsTab:"الإشعارات",notificationsTitle:"الإشعارات.",notificationsSubtitle:"سجل دائم للتنبيهات والأخطاء وتحديثات الجلسات.",noNotifications:"لا توجد إشعارات بعد.",markAllRead:"تحديد الكل كمقروء",clearNotifications:"مسح",historyTitle:"سجل الجلسات.",historySubtitle:"أعد تشغيل إعدادات سابقة أو أنهِ الجلسة واحذف السجل بأمان.",noHistory:"لا توجد جلسات سابقة بعد.",runAgain:"تشغيل مرة أخرى",terminateDelete:"إنهاء وحذف",terminateConfirm:"هل تريد إيقاف أي جلسة Colab نشطة لهذا السجل وحذفه؟",rerunStarted:"تمت إعادة تشغيل إعدادات الجلسة",historyDeleted:"تم حذف السجل",refresh:"تحديث",settings:"الإعدادات",localOnly:"وصول محلي فقط",privateTunnel:"SSH خاص · بدون نفق عام",disconnected:"غير متصل",overview:"نظرة عامة",dashTitle:"مساحة تشغيل النماذج بتاعتك.",dashSubtitle:"واجهة API متوافقة مع OpenAI، شغالة على GPU من Colab.",newSession:"جلسة جديدة",idleTitle:"الجلسة بدون استخدام",idleText:"مفيش طلبات حديثة. LocalColab مش هيوقف جلسة Colab تلقائيًا أبدًا.",sessionStatus:"حالة الجلسة",gpuMemory:"ذاكرة GPU",generationSpeed:"سرعة التوليد",requests:"الطلبات",tokensProcessed:"توكن تمت معالجتها",avgSpeed:"متوسط السرعة الأخير",activeSession:"الجلسة الحالية",runtimeLogs:"سجل التشغيل",liveActivity:"النشاط المباشر",copyLogs:"نسخ السجل",logsCopied:"تم نسخ السجل",logsCopyFailed:"تعذر نسخ السجل.",noLogsToCopy:"لا توجد سجلات للنسخ.",clear:"مسح",noLogs:"الأحداث ورسائل التشغيل هتظهر هنا.",quickRestart:"إعادة تشغيل سريعة",stopSession:"إيقاف الجلسة",gpu:"كارت الشاشة",modelFile:"ملف النموذج",contextLabel:"السياق",started:"بدأت في",configure:"الإعداد",modelTitle:"ابدأ جلسة Colab.",modelSubtitle:"اختار نموذج GGUF عام من Hugging Face. النموذج بيتحمل على Colab مش على جهازك.",chooseModel:"اختار نموذج",chooseModelHelp:"ابحث في Hugging Face أو اكتب معرف المستودع.",searchHf:"البحث في HUGGING FACE",search:"بحث",selectedModel:"النموذج المختار",changeModel:"تغيير النموذج",retry:"إعادة المحاولة",loadingFiles:"جاري تحميل ملفات GGUF…",orEnterRepo:"أو اكتب المستودع مباشرة",repoId:"معرّف مستودع HUGGING FACE",ggufFile:"ملف GGUF",loadFiles:"تحميل الملفات ↗",selectRepoFirst:"اكتب المستودع وحمّل ملفاته",publicOnly:"الإصدار الأول بيدعم المستودعات العامة فقط. اختار ملف GGUF واحد.",startRuntime:"تشغيل الجلسة",runtimeHelp:"LocalColab بيختار GPU وإعدادات مناسبة للـ quantization والـ context تلقائيًا.",autoGpu:"اختيار GPU تلقائي",autoGpuHelp:"بيجرب أنواع GPU المدعومة مع بدائل عند عدم التوفر",autoParallel:"التوازي التلقائي",autoParallelHelp:"الهدف 4 طلبات؛ يقل لـ2 أو 1 قبل تقليل الـ context",gpuOption:"كارت الشاشة (GPU)",gpuOptionHelp:"التلقائي يجرب T4 ثم L4؛ اختر T4 أو L4 لتثبيت نوع واحد",contextOption:"حجم السياق (Context)",contextOptionHelp:"عدد التوكن في الجلسة؛ القيم الأكبر تحتاج ذاكرة VRAM أكثر",parallelOption:"الطلبات المتوازية",parallelOptionHelp:"عدد الطلبات المتزامنة (وليس السياق)؛ التلقائي يتكيف تلقائيًا",notRecommended:"500k (غير موصى به)",startSession:"ابدأ الجلسة",computeNotice:"بدء الجلسة بيستهلك موارد Google Colab. مش بنشغّل جلسات أثناء الإعداد أو الاختبار.",sessionProgress:"تقدم الجلسة",startupTimeline:"مراحل التشغيل",waitingStart:"في انتظار بدء التشغيل…",gpuProvision:"تجهيز GPU",buildRuntime:"بناء أو استعادة llama.cpp",downloadModel:"تحميل النموذج إلى Colab",openTunnel:"فتح نفق SSH خاص",longOps:"تجهيز GPU والبناء والتحميل ممكن ياخدوا وقت. التقدم والسجلات هيفضلوا ظاهرين هنا.",connect:"اتصال",connectionTitle:"عنوان API المحلي.",connectionSubtitle:"استخدم بيانات الاتصال دي مع أي أداة متوافقة مع OpenAI على نفس الجهاز.",endpoint:"نقطة الاتصال",apiCredentials:"بيانات API",baseUrl:"الرابط الأساسي",modelId:"معرّف النموذج",apiKey:"مفتاح API",copy:"نسخ",copied:"تم النسخ",revealKey:"إظهار المفتاح",hideKey:"إخفاء المفتاح",rotateKey:"تغيير مفتاح API",tunnelStatus:"حالة النفق",authStatus:"تسجيل دخول COLAB",quickSetup:"إعداد سريع",useWithTools:"استخدمه مع أدواتك",envHelp:"ضيف الرابط الأساسي ومفتاح API في أداة متوافقة مع OpenAI.",keepPrivate:"خلي المفتاح خاص.",keepPrivateText:"المفتاح بيحمي API المحلي. متشاركش الرابط أو المفتاح مع أي حد.",preferences:"التفضيلات",settingsTitle:"الإعدادات وتسجيل الدخول.",settingsSubtitle:"إدارة الوصول إلى Colab والكاش المحلي وتفضيلات الواجهة.",colabAuthentication:"تسجيل الدخول إلى Google Colab",authHelp:"استخدم تسجيل الدخول الرسمي من Colab CLI. LocalColab مش بيطلب باسورد Google أو الكوكيز.",storageErrorTitle:"خطأ في تخزين بيانات الدخول",signInColab:"تسجيل الدخول باستخدام Google",withGoogleNotApp:"مع Google وليس مع التطبيق",signOut:"تسجيل الخروج",signOutConfirmActive:"في جلسة Colab شغالة حاليًا. هل تريد إيقافها قبل تسجيل الخروج لتجنب بقاء الجلسة معلقة؟",signOutForceConfirm:"تعذر التأكد من إيقاف جلسة Colab. قد لا يزال GPU يعمل في Colab. هل تريد تسجيل الخروج على أي حال؟",signedOutToast:"تم تسجيل الخروج من Google Colab",authCodeLabel:"كود التفويض من GOOGLE",verifyCode:"تحقق",authHint:"هيظهر هنا تسجيل دخول عن طريق المتصفح. ممنوع تلصق الباسورد أو الكوكيز أو بيانات الجلسة.",buildCache:"كاش بناء llama.cpp",cacheHelp:"نسخ البناء المثبتة بتتحمل مباشرة داخل Colab بشكل افتراضي. الكاش المحلي بيُستخدم فقط كبديل احتياطي لو التحميل داخل Colab فشل.",cacheLocation:"الكاش المحلي",llamaBuildsTitle:"بناء llama.cpp",llamaBuildsHelp:"اختياري: تحميل مسبق لنسخ البناء المثبتة والموثقة لكروت Colab T4 و L4 كبديل احتياطي عند تعذر التحميل.",buildDownloaded:"تم التحميل",buildNotDownloaded:"غير محمل",downloadBuild:"تحميل",redownloadBuild:"إعادة التحميل",downloadingBuild:"جاري التحميل…",driveUpload:"نسخة اختيارية على Google Drive",driveHelp:"بعد البناء، تقدر تنسخ ملف البناء إلى Google Drive. الخطوة دي اختيارية ويمكن تخطيها.",appearance:"المظهر",appearanceHelp:"اختار اللغة والثيم المفضلين.",language:"اللغة",theme:"الثيم",aboutText:"مشروع مستقل، غير تابع لـ Google أو معتمد منها. للاستخدام الشخصي فقط، وليس لبيع أو مشاركة الوصول.",footerNote:"مشروع مستقل · استخدام شخصي فقط",signedOut:"غير مسجل الدخول",authenticated:"تم تسجيل الدخول",notCached:"غير محفوظ",cached:"محفوظ",ready:"جاهز",error:"خطأ",running:"يعمل",stale:"الاتصال انقطع",provisioning:"تجهيز الموارد",working:"قيد التنفيذ",connecting:"الاتصال",reconnecting:"إعادة الاتصال",stop:"إيقاف",searching:"جاري البحث…",loading:"جاري التحميل…",copyDone:"تم النسخ",keyRotated:"تم تغيير مفتاح API",saved:"تم حفظ الإعدادات",modelSelectError:"اختار مستودع وملف GGUF الأول.",repoRequired:"اكتب معرف مستودع Hugging Face صحيح.",filesLoaded:"تم تحميل ملفات GGUF",noGguf:"مفيش ملفات GGUF في المستودع العام ده.",authStarted:"بدأ تسجيل الدخول الرسمي إلى Colab",enterAuthCode:"اكتب كود التفويض اللي ظهر من Google.",codeSent:"تم إرسال كود التفويض",starting:"بدأ تشغيل الجلسة",stopConfirm:"توقف جلسة Colab الحالية؟ ده هيحرر موارد GPU.",sessionStopped:"تم إيقاف الجلسة",stopFailed:"تعذر التأكد من إيقاف الجلسة. راجع سجل التشغيل.",restartConfirm:"تعيد تشغيل نفس النموذج على جلسة Colab جديدة؟",keyConfirm:"تغير مفتاح API المحلي؟ الأدوات الحالية هتحتاج المفتاح الجديد.",publicOnlyError:"الإصدار الأول بيدعم مستودعات Hugging Face العامة فقط.",usagePreset:"وضع الاستخدام",presetCustomized:"مخصص",presetAgent:"وكيل / برمجة",presetAgentDesc:"سياق ديناميكي · حتى قناتين، أكبر سياق لكل طلب · كاش البرومبت مفعّل",presetChat:"محادثة",presetChatDesc:"4 قنوات متوازية · سياق متوازن · كاش البرومبت مفعّل",promptCachingOption:"كاش البرومبت (Prompt caching)",promptCachingHelp:"إعادة استخدام KV cache للأجزاء المشتركة لتسريع المحادثات والوكلاء",recommendedModels:"نماذج موصى بها لكارت الشاشة",recAutoNote:"نعرض نماذج متوافقة مع T4 حتى يتم تخصيص GPU",recVerified:"تم التحقق من الأحجام في",recCtxLabel:"سياق",recHeadroomLabel:"هامش VRAM",recSlotsLabel:"قنوات",recSlotLabel:"قناة",elapsedTime:"المدة المنقضية",estComputeUnits:"تقدير وحدات الحوسبة",costEstimateNote:"نطاق تقديري تقريبي · Colab لا يوفّر الاستهلاك الدقيق",roughEstSuffix:"تقدير تقريبي",lastPromptLabel:"آخر طلب",promptShortLabel:"برومبت",cachedShortLabel:"مخبّأ",idleAutoStopTitle:"الإيقاف التلقائي عند الخمول",idleAutoStopHelp:"متوقف افتراضيًا (تحذير فقط). عند التفعيل، يتم إيقاف جلسة Colab تلقائيًا بعد N دقيقة من الخمول مع عدّ تنازلي ظاهر أولًا.",idleAutoStopToggle:"إيقاف تلقائي عند الخمول",idleAutoStopToggleHelp:"يستخدم مسار الإيقاف النظيف الحالي ويلتغي تلقائيًا عند وصول أي طلب جديد",idleAutoStopMinutes:"مهلة الخمول",idleAutoStopBannerTitle:"الجلسة خاملة — عدّ تنازلي للإيقاف التلقائي",idleAutoStopBannerText:"مفيش طلبات حديثة. سيتم إيقاف الجلسة عند انتهاء العدّ التنازلي — أي طلب جديد يلغيه.",presetSelected:"محدد",stateOn:"مفعّل",stateOff:"متوقف",useThisModel:"استخدام هذا النموذج",modelSelected:"محدد",recLoading:"جاري تحميل النماذج الموصى بها…",recEmpty:"لا توجد نماذج مقترحة مناسبة لهذا الكارت. ابحث في Hugging Face أو أدخل المستودع أدناه.",recError:"تعذر تحميل النماذج الموصى بها.",themeLight:"فاتح",themeDark:"داكن",langSwitchLabel:"EN"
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
const GPU_CU_RANGES = { T4: [1.5, 2.5], L4: [4.0, 6.0] };
function resolveClientGpuTier(gpu, gpuName){
  for(const raw of [gpu,gpuName]){
    const up=String(raw||"").trim().toUpperCase();
    if(up==="T4"||up.includes("T4"))return "T4";
    if(up==="L4"||up.includes("L4"))return "L4";
  }
  return null;
}
function formatElapsed(totalSeconds){
  const sec=Math.max(0,Math.floor(Number(totalSeconds||0)));
  const h=Math.floor(sec/3600);
  const m=Math.floor((sec%3600)/60);
  const s=sec%60;
  const pad=(n)=>String(n).padStart(2,"0");
  return h>0?`${pad(h)}:${pad(m)}:${pad(s)}`:`${m}m ${pad(s)}s`;
}
function renderLiveSessionTimers(){
  const s=currentSessionState||{};
  const elapsedEl=$("detail-elapsed");
  const costEl=$("detail-cost-estimate");
  const active=(s.status==="running"||s.status==="reconnecting")&&!!s.started_at;
  if(!active){
    if(elapsedEl)elapsedEl.textContent="—";
    if(costEl)costEl.textContent="—";
    return;
  }
  const startedMs=Date.parse(s.started_at);
  if(Number.isNaN(startedMs)){
    if(elapsedEl)elapsedEl.textContent="—";
    if(costEl)costEl.textContent="—";
    return;
  }
  const elapsedSec=Math.max(0,Math.floor((Date.now()-startedMs)/1000));
  if(elapsedEl)elapsedEl.textContent=formatElapsed(elapsedSec);
  if(costEl){
    const tier=resolveClientGpuTier(s.gpu,s.gpu_name);
    const range=tier?GPU_CU_RANGES[tier]:null;
    if(!range){
      costEl.textContent="—";
    }else{
      const hours=elapsedSec/3600;
      const lo=(hours*range[0]).toFixed(2);
      const hi=(hours*range[1]).toFixed(2);
      costEl.textContent=`~${lo}–${hi} CU (${t("roughEstSuffix")})`;
    }
  }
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
function sectionTitle(name){const titles={dashboard:t("dashboard"),auth:t("authTab"),model:t("model"),connection:t("connection"),history:t("historyTab"),notifications:t("notificationsTab"),settings:t("settings")};return titles[name]||name;}
function setActiveNav(name){
  currentActiveSection=name||"dashboard";
  document.querySelectorAll(".nav-item").forEach(b=>b.classList.toggle("active",b.dataset.tab===currentActiveSection));
  const titleEl=$("page-title");
  if(titleEl)titleEl.textContent=sectionTitle(currentActiveSection);
}
function syncToggleStates(){
  for(const [inputId,stateId] of [["prompt-caching","prompt-caching-state"],["idle-auto-stop-enabled","idle-auto-stop-state"],["drive-upload","drive-upload-state"]]){
    const input=$(inputId);
    const stateEl=$(stateId);
    if(!input||!stateEl)continue;
    const on=!!input.checked;
    stateEl.textContent=on?t("stateOn"):t("stateOff");
    stateEl.classList.toggle("is-on",on);
  }
}
function updateThemeToggleLabel(){
  const btn=$("theme-toggle");
  if(!btn)return;
  const theme=document.documentElement.dataset.theme||"dark";
  btn.textContent=theme==="dark"?`☼ ${t("themeLight")}`:`☾ ${t("themeDark")}`;
}
function applyLanguage(lang){currentLang=lang;document.documentElement.lang=lang;document.documentElement.dir=lang==="ar"?"rtl":"ltr";document.querySelectorAll("[data-i18n]").forEach(el=>{const k=el.dataset.i18n;if(translations[lang][k])el.textContent=translations[lang][k];});$("lang-toggle").textContent=t("langSwitchLabel");$("language-select").value=lang;updateThemeToggleLabel();syncToggleStates();setActiveNav(currentActiveSection);updatePerSlotContext();if(lastRecError)renderRecommendationsError(lastRecGpu);else if(lastRecPayload)renderRecommendations(lastRecPayload);renderLiveSessionTimers();renderIdleBanner();}
function applyTheme(theme){document.documentElement.dataset.theme=theme;$("theme-select").value=theme;updateThemeToggleLabel();}
function showTab(name){
  setActiveNav(name);
  const target=$(`page-${name}`);
  if(target&&typeof target.scrollIntoView==="function"){
    target.scrollIntoView({behavior:"smooth",block:"start"});
  }
  if(name==="history")loadHistory();
  if(name==="notifications")loadNotifications();
}
function initScrollSpy(){
  const sections=Array.from(document.querySelectorAll("section.page[id^='page-']"));
  if(!sections.length)return;
  const pickFromScroll=()=>{
    const marker=window.scrollY+140;
    let active=sections[0].id.replace(/^page-/,"");
    for(const sec of sections){
      if(sec.offsetTop<=marker)active=sec.id.replace(/^page-/,"");
    }
    if(window.innerHeight+window.scrollY>=document.documentElement.scrollHeight-40){
      active=sections[sections.length-1].id.replace(/^page-/,"");
    }
    if(active!==currentActiveSection)setActiveNav(active);
  };
  if(typeof IntersectionObserver==="function"){
    const observer=new IntersectionObserver((entries)=>{
      const visible=entries.filter(e=>e.isIntersecting).sort((a,b)=>a.boundingClientRect.top-b.boundingClientRect.top);
      if(visible.length){
        const name=visible[0].target.id.replace(/^page-/,"");
        if(name!==currentActiveSection)setActiveNav(name);
      }
    },{rootMargin:"-90px 0px -55% 0px",threshold:[0,0.1,0.5]});
    sections.forEach(s=>observer.observe(s));
  }
  window.addEventListener("scroll",pickFromScroll,{passive:true});
}
function statusLabel(status){const map={idle:t("ready"),running:t("running"),error:t("error"),stale:t("stale"),provisioning:t("provisioning"),bootstrapping:t("working"),connecting_tunnel:t("connecting"),reconnecting:t("reconnecting"),authenticating:t("working")};return map[status]||status||t("ready");}
function formatTime(value){if(!value)return "—";const d=new Date(value);return Number.isNaN(d.getTime())?"—":d.toLocaleString(currentLang==="ar"?"ar-EG":"en-US",{hour:"2-digit",minute:"2-digit",month:"short",day:"numeric"});}
function updateState(data){
  const s=data.session||{};currentSessionState=s;currentAuthState=data.auth||{};const running=s.status==="running";const status=s.status||"idle";
  $("stat-state").textContent=statusLabel(status);$("stat-gpu").textContent=s.gpu_name||s.gpu||"No GPU allocated";
  $("stat-speed").textContent=Number(s.generation_speed||0).toFixed(1);$("stat-requests").textContent=Number(s.request_count||0).toLocaleString();$("stat-tokens").textContent=Number(s.token_count||0).toLocaleString();
  const pcFoot=$("stat-prompt-cache");
  if(pcFoot){
    const lastPt=Number(s.last_prompt_tokens||0);
    const lastCt=Number(s.last_cached_tokens||0);
    const cacheReported=!!s.last_cache_reported||lastCt>0;
    if(lastPt>0){
      if(cacheReported){
        const pct=Math.round((lastCt/lastPt)*100);
        pcFoot.textContent=`${t("lastPromptLabel")}: ${lastPt.toLocaleString()} ${t("promptShortLabel")} · ${lastCt.toLocaleString()} ${t("cachedShortLabel")} (${pct}%)`;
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
    cachedTotalEl.textContent=totalCached>0?` · ${totalCached.toLocaleString()} ${t("cachedShortLabel")}`:"";
  }
  renderLiveSessionTimers();
  const total=Number(s.vram_total_gb||0),free=Number(s.vram_free_gb||0);$("stat-vram").textContent=total?`${(total-free).toFixed(1)} / ${total.toFixed(1)} GB`:"—";$("vram-bar").style.width=total?`${Math.max(0,Math.min(100,(total-free)/total*100))}%`:"0%";$("stat-gpu-name").textContent=s.gpu_name||"Waiting for a session";
  $("active-model").textContent=s.repo_id||"No model running";$("detail-gpu").textContent=s.gpu_name||s.gpu||"—";$("detail-file").textContent=s.filename||"—";$("detail-started").textContent=formatTime(s.started_at);
  const ctxEl=$("detail-context");
  if(ctxEl){
    if(s.sizing_summary){ctxEl.textContent=s.sizing_summary;}
    else if(s.context){const p=Math.max(1,Number(s.parallel||1));const ps=Number(s.per_slot_context||Math.floor(s.context/p));ctxEl.textContent=`Context ${ps} x ${p} ${p===1?"slot":"slots"}`;}
    else{ctxEl.textContent="—";}
  }
  const pill=$("session-pill");pill.textContent=`● ${statusLabel(status)}`;pill.className=`status-pill ${running?"status-running":status==="error"||status==="stale"?"status-error":"status-idle"}`;
  $("header-status").textContent=statusLabel(status);$("header-status-dot").classList.toggle("is-running",running);
  $("stop-session").disabled=!(running||status==="stale"||status==="error"||!!s.session_name);$("quick-restart").disabled=!(s.repo_id&&s.filename);
  renderIdleBanner();
  $("progress-percent").textContent=`${Number(s.progress||0)}%`;$("large-progress-fill").style.width=`${Number(s.progress||0)}%`;$("progress-message").textContent=s.message||t("waitingStart");
  updateTimeline(status,s.progress||0,s.step_progress);
  $("tunnel-status").textContent=data.connection?.tunnel_status||"Disconnected";
  $("connection-auth").textContent=data.auth?.authenticated?t("authenticated"):t("signedOut");
  $("auth-pill").textContent=data.auth?.authenticated?t("authenticated"):t("signedOut");$("auth-pill").className=`status-pill ${data.auth?.authenticated?"status-running":"status-idle"}`;
  renderAuthStorageState(data.auth||{});$("auth-start").textContent=data.auth?.authenticated?(currentLang==="ar"?"تجديد تسجيل الدخول":"Refresh Google sign-in"):t("signInColab");
  $("auth-signout").hidden=!data.auth?.authenticated;
  if(data.auth?.authenticated){$("auth-code").value="";setAuthError("");}
  $("cache-pill").textContent=data.cache?.build_cached?t("cached"):t("notCached");$("cache-pill").className=`status-pill ${data.cache?.build_cached?"status-running":"status-idle"}`;
  if(Array.isArray(data.builds))renderBuilds(data.builds);
  if(data.connection?.api_key)apiKeyValue=data.connection.api_key;
  $("base-url").textContent=data.connection?.base_url||"http://127.0.0.1:8765/v1";
  const modelId=data.connection?.model_id||"";
  $("model-id").textContent=modelId||"—";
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
    if(autoStopEl)autoStopEl.checked=!!data.settings.idle_auto_stop_enabled;
    if(autoStopMinEl){
      autoStopMinEl.value=String(data.settings.idle_auto_stop_minutes||30);
      autoStopMinEl.disabled=!data.settings.idle_auto_stop_enabled;
    }
    updatePerSlotContext();
    updateVramWarning();
    syncToggleStates();
    const activeTierKey=`${data.settings.gpu_selection||"AUTO"}:${s.gpu||""}:${running?"1":"0"}`;
    if(activeTierKey!==lastRecTierKey){
      loadRecommendations(data.settings.gpu_selection||"AUTO",activeTierKey);
    }else{
      syncSelectedRecCard($("repo-id")?.value?.trim()||"");
    }
  }
}
function updateTimeline(status,progress,stepProgress=null){
  const keys=["provision","build","model","tunnel"];
  let fallback={provision:0,build:0,model:0,tunnel:0};
  if(status==="provisioning")fallback={provision:50,build:0,model:0,tunnel:0};
  else if(["bootstrapping","inspecting_gpu","gpu_ready"].includes(status))fallback={provision:100,build:0,model:0,tunnel:0};
  else if(["restoring_build","downloading_build","building"].includes(status))fallback={provision:100,build:50,model:0,tunnel:0};
  else if(["selecting_quant","downloading_model"].includes(status))fallback={provision:100,build:100,model:50,tunnel:0};
  else if(["starting_server","saving_build"].includes(status))fallback={provision:100,build:100,model:100,tunnel:0};
  else if(status==="connecting_tunnel"||status==="reconnecting")fallback={provision:100,build:100,model:100,tunnel:50};
  else if(status==="running")fallback={provision:100,build:100,model:100,tunnel:100};
  const sp=(stepProgress&&typeof stepProgress==="object")?stepProgress:fallback;
  document.querySelectorAll(".timeline-item").forEach((el,i)=>{
    const key=el.dataset.step||keys[i];
    const pct=Math.max(0,Math.min(100,Number(sp[key]??fallback[key]??0)));
    el.classList.toggle("done",pct>=100);
    el.classList.toggle("active",pct>0&&pct<100);
    const label=el.querySelector("small");
    if(label)label.textContent=`${pct}%`;
  });
}
function renderKey(){$("api-key").textContent=keyVisible?apiKeyValue:"•".repeat(Math.min(28,apiKeyValue.length||24));}
function appendLog(message,level="info",time=new Date()){const list=$("log-list");const empty=list.querySelector(".empty-state");if(empty)empty.remove();const row=document.createElement("div");row.className=`log-line ${level}`;const ts=document.createElement("span");ts.className="log-time";ts.textContent=new Date(time).toLocaleTimeString([],{hour:"2-digit",minute:"2-digit",second:"2-digit"});const msg=document.createElement("span");msg.className="log-message";msg.textContent=String(message).slice(0,450);row.append(ts,msg);list.append(row);while(list.children.length>150)list.firstElementChild.remove();list.scrollTop=list.scrollHeight;}
function setAuthError(message=""){
  const el=$("auth-error");
  el.hidden=!message;
  el.textContent=message;
}
function openAuthUrlOnce(url){
  if(!isValidGoogleAuthUrl(url)||url===lastOpenedAuthUrl)return;
  lastOpenedAuthUrl=url;
  window.open(url,"_blank","noopener,noreferrer");
}
function renderAuthStorageState(auth){
  const err=auth?.storage_error||"";
  $("auth-storage-error").hidden=!err;
  $("auth-storage-error-text").textContent=err;
  $("auth-start").disabled=auth?.storage_writable===false;
}
function showAuthControls(data){
  const waiting=!!data.awaiting_code||data.status==="awaiting_code";
  const hasCode=!!$("auth-code").value.trim();
  const showCode=waiting||(data.status==="error"&&hasCode);
  $("auth-code-row").hidden=!showCode;
  $("auth-code-label").hidden=!showCode;
  if(data.status==="error"&&(data.error||data.message)){
    setAuthError(data.error||data.message);
  }else if(data.status==="authenticated"||data.authenticated){
    setAuthError("");
  }else if(data.status==="signed_out"){
    $("auth-code").value="";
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
function renderHistory(items){
  const list=$("history-list");
  list.replaceChildren();
  if(!items||!items.length){
    const empty=document.createElement("div");
    empty.className="panel empty-state";
    const icon=document.createElement("span");icon.textContent="◷";
    const p=document.createElement("p");p.textContent=t("noHistory");
    empty.append(icon,p);
    list.append(empty);
    return;
  }
  for(const item of items){
    const card=document.createElement("article");
    card.className="panel history-card";
    const info=document.createElement("div");
    info.className="history-info";
    const head=document.createElement("div");
    head.className="history-head";
    const title=document.createElement("b");title.textContent=item.repo_id||"—";
    head.append(title);
    if(item.quantization){const q=document.createElement("code");q.textContent=item.quantization;head.append(q);}
    const st=String(item.final_status||"idle");
    const pill=document.createElement("span");
    pill.className=`status-pill ${st==="running"?"status-running":st==="error"||st==="stale"?"status-error":"status-idle"}`;
    pill.textContent=st;
    head.append(pill);
    const fileEl=document.createElement("div");
    fileEl.className="history-file";
    fileEl.textContent=item.filename||"—";
    const meta=document.createElement("div");
    meta.className="history-meta";
    const gpu=item.gpu_allocated||item.gpu_selection||"AUTO";
    const ctx=item.context_size||"AUTO";
    const par=item.parallel_requests||"AUTO";
    const addMeta=(label,val)=>{const s=document.createElement("span");s.textContent=`${label}: `;const b=document.createElement("b");b.textContent=val;s.append(b);meta.append(s);};
    addMeta("GPU",gpu);
    addMeta("Context",ctx);
    addMeta("Parallel",par);
    addMeta("Started",formatTime(item.started_at));
    if(item.ended_at)addMeta("Ended",formatTime(item.ended_at));
    info.append(head,fileEl,meta);
    if(item.error){
      const err=document.createElement("p");
      err.className="auth-error-msg";
      err.textContent=item.error;
      info.append(err);
    }
    const actions=document.createElement("div");
    actions.className="history-actions";
    const rerun=document.createElement("button");
    rerun.type="button";
    rerun.className="button button-secondary";
    rerun.dataset.rerunId=item.id;
    rerun.textContent=t("runAgain");
    rerun.onclick=()=>rerunHistory(item.id);
    const del=document.createElement("button");
    del.type="button";
    del.className="button button-danger";
    del.dataset.deleteId=item.id;
    del.textContent=t("terminateDelete");
    del.onclick=()=>deleteHistory(item.id);
    actions.append(rerun,del);
    card.append(info,actions);
    list.append(card);
  }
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
function connectEvents(){if(uiLocked)return;if(socket&&socket.readyState<=1)return;const protocol=location.protocol==="https:"?"wss":"ws";socket=new WebSocket(`${protocol}://${location.host}/api/events`);socket.onmessage=(event)=>{let e;try{e=JSON.parse(event.data);}catch{return;}if(e.type==="log")appendLog(e.message,e.level||"info",e.time);else if(e.type==="notification"){const n=e.notification;if(n&&n.id&&!seenNotifIds.has(n.id)){seenNotifIds.add(n.id);notify(n.message,n.level||"info",{persist:false});loadNotifications();}}else if(e.type==="build"){if(e.message)appendLog(e.message,e.status==="error"?"error":"info",e.time);if(e.tier){const card=document.querySelector(`[data-build-card="${e.tier}"]`);if(card){const progWrap=card.querySelector(".build-progress");const progFill=progWrap?.querySelector(".progress-fill");if(progWrap&&progFill){progWrap.hidden=e.status!=="downloading";progFill.style.width=`${Math.max(0,Math.min(100,Number(e.progress||0)))}%`;}}}refreshState();}else if(e.type==="session"||e.type==="metrics"||e.type==="auth"||e.type==="tunnel"||e.type==="idle_warning"||e.type==="idle_auto_stop"){if(e.message)appendLog(e.message,e.status==="error"||e.status==="stop_failed"?"error":e.status==="warning"||e.status==="countdown"||e.status==="stopping"?"warning":"info",e.time);if(e.type==="auth"){showAuthControls({status:e.status,auth_url:e.auth_url,error:e.error,message:e.message,awaiting_code:e.status==="awaiting_code"});if(e.auth_url)openAuthUrlOnce(e.auth_url);if(e.status==="authenticated"||e.status==="signed_out"){$("auth-code").value="";lastAutoSubmittedCode="";setAuthError("");}}refreshState();}};socket.onclose=(ev)=>{if(ev.code===1008)return;setTimeout(connectEvents,3000);};}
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
  const fileGb=file.size_bytes/(1024**3);
  const estimated=fileGb*1.15;
  const gpu=($("gpu-selection")?.value||"AUTO").toUpperCase();
  let msg="";
  if(gpu==="L4"){
    if(estimated>22.0)msg=`Selected file (${fileGb.toFixed(2)} GB) likely exceeds L4 GPU VRAM (~24 GB total). Consider a smaller quantization.`;
  }else if(gpu==="T4"){
    if(estimated>14.0)msg=`Selected file (${fileGb.toFixed(2)} GB) likely exceeds T4 GPU VRAM (~15 GB total). Consider a smaller quantization or L4.`;
  }else{
    if(estimated>22.0)msg=`Selected file (${fileGb.toFixed(2)} GB) likely exceeds both T4 (~15 GB) and L4 (~24 GB) GPU VRAM. Consider a smaller quantization.`;
    else if(estimated>14.0)msg=`Selected file (${fileGb.toFixed(2)} GB) likely exceeds T4 GPU VRAM (~15 GB) and will require L4 (~24 GB).`;
  }
  const trimmed=String(msg||"").trim();
  warnEl.hidden=!trimmed;
  textEl.textContent=trimmed;
}
function isValidRepoId(value){return /^[^/\s]+\/[^/\s]+$/.test((value||"").trim());}
async function searchModels(){const query=$("model-search").value.trim();if(!query){notify(t("searchHf"),"warning");return;}const btn=$("search-models");btn.disabled=true;btn.textContent=t("searching");$("search-results").hidden=false;$("search-results").replaceChildren();try{const data=await api(`/api/hf/search?q=${encodeURIComponent(query)}`);searchResults=data.items||[];if(!searchResults.length){appendLog(t("noGguf"),"warning");return;}for(const item of searchResults){const button=document.createElement("button");button.className="search-result";const name=document.createElement("b");name.textContent=item.repo_id;const meta=document.createElement("small");meta.textContent=`${Number(item.downloads||0).toLocaleString()} downloads`;button.append(name,meta);button.onclick=()=>{$("repo-id").value=item.repo_id;searchResults=[];$("search-results").replaceChildren();$("search-results").hidden=true;$("selected-model-name").textContent=item.repo_id;$("selected-model-banner").hidden=false;syncSelectedRecCard(item.repo_id);loadFiles(true);};$("search-results").append(button);}}catch(e){notify(e.message,"error");}finally{btn.disabled=false;btn.textContent=t("search");}}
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
  const pill=$("rec-tier-pill");
  const meta=$("rec-meta");
  if(!list||!payload)return;
  lastRecPayload=payload;
  lastRecError="";
  const eff=payload.effective_tier||"T4";
  const req=payload.requested_tier||"AUTO";
  const vram=payload.vram_gb||15;
  if(pill)pill.textContent=`${eff} · ${vram} GB`;
  if(meta){
    const parts=[];
    if(req==="AUTO"&&eff==="T4")parts.push(t("recAutoNote"));
    if(payload.verified_date)parts.push(`${t("recVerified")} ${payload.verified_date}`);
    meta.textContent=parts.join(" · ");
  }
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
    return;
  }
  const currentRepo=($("repo-id")?.value||"").trim();
  for(const item of items){
    const btn=document.createElement("button");
    btn.type="button";
    const isSelected=!!currentRepo&&currentRepo===item.repo_id;
    btn.className=`rec-card${isSelected?" is-selected":""}`;
    btn.dataset.repoId=item.repo_id;
    btn.dataset.filename=item.filename;
    btn.title=item.repo_id;
    const head=document.createElement("div");
    head.className="rec-card-head";
    const name=document.createElement("b");
    name.textContent=item.name;
    const badgeGroup=document.createElement("span");
    badgeGroup.className="rec-quant-size";
    const badge=document.createElement("code");
    badge.textContent=item.quant;
    const size=document.createElement("span");
    size.className="rec-size";
    size.textContent=`${Number(item.size_gb||0).toFixed(2)} GB`;
    badgeGroup.append(badge,size);
    head.append(name,badgeGroup);
    const repo=document.createElement("div");
    repo.className="rec-repo";
    repo.textContent=item.repo_id;
    const stats=document.createElement("div");
    stats.className="rec-fit";
    const par=Number(item.expected_parallel||1);
    const psShort=formatCtxShort(item.expected_per_slot_context||item.expected_context);
    const slotWord=par===1?t("recSlotLabel"):t("recSlotsLabel");
    const ctxSpan=document.createElement("span");
    ctxSpan.className="rec-fit-item";
    ctxSpan.textContent=par>1
      ?`~${formatCtxShort(item.expected_context)} ${t("recCtxLabel")} · ${par} ${slotWord} (${psShort}/${t("recSlotLabel")})`
      :`~${formatCtxShort(item.expected_context)} ${t("recCtxLabel")} · 1 ${t("recSlotLabel")}`;
    const headroomSpan=document.createElement("span");
    headroomSpan.className="rec-fit-item";
    headroomSpan.textContent=`${Number(item.vram_headroom_gb||0).toFixed(1)} GB ${t("recHeadroomLabel")}`;
    stats.append(ctxSpan,headroomSpan);
    const cta=document.createElement("div");
    cta.className="rec-card-cta";
    const ctaLabel=document.createElement("span");
    ctaLabel.textContent=isSelected?t("modelSelected"):t("useThisModel");
    const ctaArrow=document.createElement("span");
    ctaArrow.setAttribute("aria-hidden","true");
    ctaArrow.textContent=isSelected?"✓":(currentLang==="ar"?"←":"→");
    cta.append(ctaLabel,ctaArrow);
    btn.append(head,repo,stats,cta);
    btn.addEventListener("click",async()=>{
      $("repo-id").value=item.repo_id;
      searchResults=[];
      $("search-results").replaceChildren();
      $("search-results").hidden=true;
      $("selected-model-name").textContent=item.repo_id;
      $("selected-model-banner").hidden=false;
      syncSelectedRecCard(item.repo_id);
      const focusTarget=$("selected-model-banner");
      if(focusTarget&&typeof focusTarget.scrollIntoView==="function"){
        focusTarget.scrollIntoView({behavior:"smooth",block:"center"});
      }
      highlightFilledModelFields();
      await loadFiles(true,item.filename);
      highlightFilledModelFields();
    });
    list.append(btn);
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
async function loadFiles(force=false, preferredFilename=""){
  const repo=$("repo-id").value.trim();
  if(!repo){notify(t("repoRequired"),"warning");return;}
  if(!force&&repo===loadedRepoId&&loadedFiles.length){
    if(preferredFilename&&loadedFiles.some(f=>f.filename===preferredFilename)){
      $("model-file").value=preferredFilename;
      $("quant-fallback-text").textContent="";
      $("quant-fallback-notice").hidden=true;
      updateVramWarning();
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
    updateVramWarning();
    notify(t("filesLoaded"),"success");
  }catch(e){
    loadedRepoId="";
    loadedFiles=[];
    $("files-error-text").textContent=e.message;
    $("files-error").hidden=false;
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
async function startSession(){const repo=$("repo-id").value.trim(),filename=$("model-file").value;if(!repo||!filename){notify(t("modelSelectError"),"warning");return;}const gpu_selection=$("gpu-selection").value||"AUTO",context_size=$("context-size").value||"AUTO",parallel_requests=$("parallel-requests").value||"AUTO",prompt_caching=$("prompt-caching")?$("prompt-caching").checked:true;const btn=$("start-session");btn.disabled=true;try{await api("/api/session/start",{method:"POST",body:JSON.stringify({repo_id:repo,filename,gpu_selection,context_size,parallel_requests,usage_preset:currentUsagePreset,prompt_caching})});notify(t("starting"),"info");showTab("model");await refreshState();}catch(e){notify(e.message,"error");}finally{btn.disabled=false;}}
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
async function updateSettings(patch){try{await api("/api/settings",{method:"PATCH",body:JSON.stringify(patch)});notify(t("saved"),"success");}catch(e){notify(e.message,"error");}}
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
document.querySelectorAll(".nav-item").forEach(b=>b.addEventListener("click",()=>showTab(b.dataset.tab)));
$("go-model").onclick=()=>showTab("model");$("search-models").onclick=searchModels;$("retry-load-files").onclick=()=>loadFiles(true);$("change-model").onclick=()=>{$("selected-model-banner").hidden=true;$("search-results").hidden=false;$("model-search").focus();};$("model-file").addEventListener("change",updateVramWarning);
$("repo-id").addEventListener("input",()=>{clearTimeout(repoLoadTimer);const val=$("repo-id").value.trim();syncSelectedRecCard(val);if(isValidRepoId(val)){repoLoadTimer=setTimeout(()=>loadFiles(),500);}});
$("repo-id").addEventListener("blur",()=>{clearTimeout(repoLoadTimer);const val=$("repo-id").value.trim();if(isValidRepoId(val)&&val!==loadedRepoId)loadFiles();});
$("repo-id").addEventListener("keydown",(ev)=>{if(ev.key==="Enter"){ev.preventDefault();clearTimeout(repoLoadTimer);if(isValidRepoId($("repo-id").value))loadFiles(true);}});
$("start-session").onclick=startSession;$("stop-session").onclick=stopSession;$("quick-restart").onclick=quickRestart;$("auth-start").onclick=startAuth;$("auth-signout").onclick=signOutAuth;$("auth-submit").onclick=()=>submitAuthCode(false);
$("auth-code").addEventListener("input",()=>{lastAutoSubmittedCode="";});
$("auth-code").addEventListener("paste",()=>{clearTimeout(pasteVerifyTimer);pasteVerifyTimer=setTimeout(()=>submitAuthCode(true),250);});
async function copyLogs(){
  const rows=Array.from(document.querySelectorAll("#log-list .log-line"));
  if(!rows.length){notify(t("noLogsToCopy"),"info");return;}
  const text=rows.map(row=>{
    const ts=row.querySelector(".log-time")?.textContent?.trim()||"";
    const msg=row.querySelector(".log-message")?.textContent||"";
    return ts?`[${ts}] ${msg}`:msg;
  }).join("\n");
  try{
    await navigator.clipboard.writeText(text);
    notify(t("logsCopied"),"success");
  }catch{
    notify(t("logsCopyFailed"),"error");
  }
}
$("copy-logs").onclick=copyLogs;
$("clear-logs").onclick=()=>{$("log-list").replaceChildren();const empty=document.createElement("div");empty.className="empty-state";const p=document.createElement("p");p.textContent=t("noLogs");empty.append(p);$("log-list").append(empty);};
$("lang-toggle").onclick=()=>{const next=currentLang==="en"?"ar":"en";applyLanguage(next);updateSettings({language:next});};$("theme-toggle").onclick=()=>{const next=document.documentElement.dataset.theme==="dark"?"light":"dark";applyTheme(next);updateSettings({theme:next});};
$("language-select").onchange=e=>{applyLanguage(e.target.value);updateSettings({language:e.target.value});};$("theme-select").onchange=e=>{applyTheme(e.target.value);updateSettings({theme:e.target.value});};$("drive-upload").onchange=e=>{syncToggleStates();updateSettings({upload_build_to_drive:e.target.checked});};
if($("idle-auto-stop-enabled"))$("idle-auto-stop-enabled").onchange=e=>{const enabled=e.target.checked;const minEl=$("idle-auto-stop-minutes");if(minEl)minEl.disabled=!enabled;syncToggleStates();updateSettings({idle_auto_stop_enabled:enabled,idle_auto_stop_minutes:Number(minEl?.value||30)});};
if($("idle-auto-stop-minutes"))$("idle-auto-stop-minutes").onchange=e=>{updateSettings({idle_auto_stop_minutes:Number(e.target.value)});};
$("gpu-selection").onchange=e=>{updateSettings({gpu_selection:e.target.value});updateVramWarning();loadRecommendations(e.target.value);};
$("context-size").onchange=e=>{markPresetCustom({context_size:e.target.value});};
$("parallel-requests").onchange=e=>{markPresetCustom({parallel_requests:e.target.value});};
if($("prompt-caching"))$("prompt-caching").onchange=e=>{syncToggleStates();markPresetCustom({prompt_caching:e.target.checked});};
document.querySelectorAll("[data-preset]").forEach(btn=>btn.addEventListener("click",()=>applyUsagePreset(btn.dataset.preset)));
$("reveal-key").onclick=async()=>{try{if(!keyVisible){await ensureApiKey();}keyVisible=!keyVisible;renderKey();$("reveal-key").textContent=keyVisible?t("hideKey"):t("revealKey");}catch(e){notify(e.message,"error");}};$("rotate-key").onclick=async()=>{if(!confirm(t("keyConfirm")))return;try{const d=await api("/api/key/rotate",{method:"POST"});apiKeyValue=d.api_key;keyVisible=true;renderKey();notify(t("keyRotated"),"success");}catch(e){notify(e.message,"error");}};
document.querySelectorAll("[data-copy]").forEach(b=>b.onclick=async()=>{try{const target=b.dataset.copy;const value=target==="api-key"?await ensureApiKey():$(target).textContent;await copyText(value,b);}catch(e){notify(e.message,"error");}});document.querySelectorAll("[data-copy-text]").forEach(b=>b.onclick=()=>copyText(b.dataset.copyText.replaceAll("\\n","\n"),b));
$("notif-mark-read").onclick=markAllNotificationsRead;
$("notif-clear").onclick=clearAllNotifications;
$("refresh-history").onclick=loadHistory;
document.querySelectorAll("[data-build-tier]").forEach(b=>b.onclick=()=>downloadBuild(b.dataset.buildTier));
$("admin-unlock-form").onsubmit=async(ev)=>{ev.preventDefault();const token=$("admin-token-input").value.trim();if(!token)return;try{await api("/api/ui/unlock",{method:"POST",body:JSON.stringify({token})});hideUnlock();const data=await api("/api/state");updateState(data);showAuthControls(data.auth||{});applyLanguage(data.settings?.language||"en");applyTheme(data.settings?.theme||"dark");connectEvents();loadHistory();loadNotifications();}catch(e){showUnlock(e.message||"Invalid admin token.");}};

initScrollSpy();
(async()=>{try{const data=await api("/api/state");updateState(data);showAuthControls(data.auth||{});applyLanguage(data.settings?.language||"en");applyTheme(data.settings?.theme||"dark");loadHistory();loadNotifications();}catch(e){if(!uiLocked)appendLog(e.message,"error");}connectEvents();await refreshState();setInterval(refreshState,15000);setInterval(renderLiveSessionTimers,1000);setInterval(renderIdleBanner,1000);})();
