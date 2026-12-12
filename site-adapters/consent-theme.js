  const CSS_VERSION = 'v16';

  const criticalStyles = [
    '#pcz-modal{background:var(--modal-backdrop,rgba(9,31,59,.58));-webkit-backdrop-filter:var(--modal-backdrop-filter,blur(4px));backdrop-filter:var(--modal-backdrop-filter,blur(4px));}',
    'body.consent-blocked:has(#pcz-modal.pcz-visible):before{opacity:0!important;pointer-events:none!important;-webkit-backdrop-filter:none;backdrop-filter:none;}',
    '#pcz-banner .pcz-card{background:#fff;color:#091f3b;border:1px solid rgba(9,31,59,.14);box-shadow:0 10px 26px rgba(9,31,59,.1);border-radius:10px;}',
    '#pcz-modal .pcz-panel{--pcz-panel-radius:var(--modal-radius,12px);position:relative;background:var(--modal-surface,#fff);color:#091f3b;border:4px solid var(--modal-border,#091f3b);box-shadow:var(--modal-shadow,0 24px 56px rgba(9,31,59,.16));border-radius:var(--pcz-panel-radius);}',
    '@media(max-width:640px){#pcz-modal .pcz-panel{--pcz-panel-radius:var(--modal-radius-mobile,12px);}}',
    '#pcz-modal .pcz-panel:before{display:none;}',
    '#pcz-banner .pcz-body,#pcz-modal .policy-lead,#pcz-modal .pref-description{color:#334155;}',
    '#pcz-modal .pcz-save-preferences{background:#091f3b;color:#fff;border-color:#091f3b;border-radius:10px;min-height:44px;}',
    '#pcz-banner .pcz-primary,#pcz-banner .pcz-secondary{background:#fff;color:#091f3b;border-color:#091f3b;border-radius:10px;min-height:44px;box-shadow:none;}',
    '#pcz-banner .pcz-link{color:#091f3b!important;}',
    '#pcz-banner .pcz-close{background:#fff;color:#334155;border-color:rgba(9,31,59,.16);}',
    '#pcz-modal .pcz-panel-close{width:44px;height:44px;border-radius:12px;background:var(--surface-accent,#eef2f7);color:#334155;border-color:var(--border-1,#cbd5e1);font-size:28px;line-height:1;}',
    // Match the banner's geometry before its optional stylesheet arrives.
    // Mobile replaces the space reserved by no-js.js in the same frame.
    '#pcz-banner,#pcz-modal{--modal-accent:#091f3b;--modal-radius:12px;--modal-radius-mobile:12px;--modal-border:#091f3b;--modal-surface:#fff;--pcz-accent:#091f3b;--pcz-link:#091f3b;--cta-blue:#091f3b;--cta-blue-gradient:#091f3b;--cta-blue-shadow:none;--cta-blue-shadow-hover:none;font:16px/1.5 var(--font-sans,"Inter","Segoe UI",Arial,sans-serif);color:#091f3b;}',
    '#pcz-banner *,#pcz-modal *{box-sizing:border-box;}#pcz-banner :is(button,a),#pcz-modal :is(button,a){font:inherit;}',
    '.pcz-hidden{display:none!important;}',
    '#pcz-banner{position:fixed;inset-inline:0;bottom:0;z-index:99999;padding:10px max(16px,env(safe-area-inset-right)) max(10px,env(safe-area-inset-bottom)) max(16px,env(safe-area-inset-left));background:transparent;transform:translateY(140%);opacity:0;pointer-events:none;}',
    '#pcz-banner.pcz-visible{transform:translateY(0);opacity:1;}#pcz-banner.pcz-exit{opacity:0;transform:translateY(140%);}',
    '#pcz-banner .pcz-card{position:relative;width:min(920px,100%);margin-inline:auto;display:grid;grid-template-columns:minmax(0,1fr) auto;gap:10px 16px;align-items:center;padding:10px 52px 10px 14px;pointer-events:auto;}',
    '#pcz-banner .pcz-copy{min-width:0;}#pcz-banner .pcz-body{margin:0;max-width:66ch;font-size:.86rem;line-height:1.36;}',
    '#pcz-banner .pcz-actions{display:flex;flex-wrap:wrap;gap:8px;justify-content:flex-end;align-items:center;}',
    '#pcz-banner :is(.pcz-btn,.pcz-close,.pcz-link){appearance:none;border:1px solid transparent;cursor:pointer;}#pcz-banner .pcz-btn{min-height:44px;padding:8px 12px;border-radius:10px;font-size:.92rem;font-weight:600;line-height:1.2;text-decoration:none;white-space:normal;}',
    '#pcz-banner .pcz-link{padding:0;border:0;background:transparent;text-decoration:underline;}#pcz-banner .pcz-inline-link{display:inline;max-width:100%;font-weight:600;white-space:normal;}',
    '#pcz-banner .pcz-close{position:absolute;top:50%;right:14px;width:32px;height:32px;display:grid;place-items:center;border-radius:999px;transform:translateY(-50%);}',
    '#pcz-modal{position:fixed;inset:0;z-index:100000;display:flex;align-items:center;justify-content:center;padding:max(18px,env(safe-area-inset-top)) max(18px,env(safe-area-inset-right)) max(18px,env(safe-area-inset-bottom)) max(18px,env(safe-area-inset-left));opacity:0;pointer-events:none;}#pcz-modal.pcz-visible{opacity:1;pointer-events:auto;}',
    '#pcz-modal .pcz-panel{width:min(640px,100%);max-height:calc(100svh - 36px);display:grid;grid-template-rows:auto minmax(0,1fr) auto;gap:16px;overflow:hidden;margin:0;padding:20px;}',
    '#pcz-modal .pcz-panel-head{position:relative;min-height:44px;margin:0;padding-right:56px;}#pcz-modal .pcz-panel-head h2{margin:0;font-size:clamp(1.35rem,2.5vw,1.75rem);line-height:1.2;}#pcz-modal .pcz-panel-close{position:absolute;top:0;right:0;}#pcz-modal .pcz-panel-body{min-height:0;overflow-y:auto;overscroll-behavior:contain;scrollbar-gutter:stable;padding:3px;}#pcz-modal .pcz-panel-actions{padding-top:12px;border-top:1px solid #cbd5e1;}#pcz-modal .pcz-save-preferences{width:100%;margin:0;padding:12px 16px;}',
    '#pcz-modal .policy-lead{margin:0 0 14px;font-size:.97rem;line-height:1.6;}#pcz-modal .pref-grid{display:grid;gap:12px;}#pcz-modal .pref-option{display:grid;gap:6px;padding:12px;border:1px solid #cbd5e1;border-radius:10px;background:#eef2f7;}#pcz-modal .pref-toggle,#pcz-modal .pref-status-row{display:grid;grid-template-columns:minmax(0,1fr) auto;align-items:center;gap:12px;width:100%;min-height:44px;padding:6px 8px;border:1px solid transparent;border-radius:10px;background:transparent;color:#091f3b;text-align:left;}#pcz-modal .pref-label-group{display:grid;gap:4px;min-width:0;}#pcz-modal .pref-label{font-size:1rem;font-weight:600;line-height:1.35;overflow-wrap:anywhere;}#pcz-modal .pref-helper{font-size:.82rem;line-height:1.45;}#pcz-modal .pref-description{margin:0;padding:0 8px;font-size:.92rem;line-height:1.55;}#pcz-modal .pref-state{padding:4px 10px;font-size:.76rem;font-weight:700;}#pcz-modal .pref-toggle[aria-pressed="true"]{background:#091f3b;color:#fff;}',
    '#pcz-modal .pref-status-row{display:flex;flex-wrap:wrap;}#pcz-modal .pref-status-row .pref-label-group{flex:1 1 8rem;}#pcz-modal .pref-status-row .pref-state{flex:0 0 auto;}',
    '@media(max-width:900px){#pcz-banner .pcz-card{grid-template-columns:1fr;align-items:start;gap:8px;padding:10px 46px 10px 12px;}#pcz-banner .pcz-actions{justify-content:flex-start;}#pcz-banner .pcz-btn{min-height:44px;}}',
    '@media(max-width:640px){#pcz-banner{padding:6px max(8px,env(safe-area-inset-right)) max(6px,env(safe-area-inset-bottom)) max(8px,env(safe-area-inset-left));}#pcz-banner .pcz-card{border-radius:8px;gap:8px;padding:10px;}#pcz-banner .pcz-body{max-width:none;font-size:.8rem;line-height:1.32;}#pcz-banner .pcz-actions{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));width:100%;gap:6px;}#pcz-banner .pcz-btn{width:100%;min-height:44px;padding:6px 8px;font-size:.8rem;justify-content:center;text-align:center;}#pcz-banner .pcz-close{right:8px;}#pcz-modal{align-items:center;padding:max(16px,env(safe-area-inset-top)) max(16px,env(safe-area-inset-right)) max(16px,env(safe-area-inset-bottom)) max(16px,env(safe-area-inset-left));}#pcz-modal .pcz-panel{max-height:calc(100svh - max(16px,env(safe-area-inset-top)) - max(16px,env(safe-area-inset-bottom)));gap:12px;padding:16px;}}',
    '@media(max-width:768px),(max-width:959px) and (max-height:619px){body.has-mobile-site-masthead #pcz-banner{--consent-bottom:calc(max(env(safe-area-inset-bottom,0px),var(--consent-footer-height,var(--personal-footer-block-size,76px))) + 8px);position:fixed;inset:auto max(8px,env(safe-area-inset-right)) var(--consent-bottom) max(8px,env(safe-area-inset-left));padding:0;width:auto;}body.has-mobile-site-masthead #pcz-banner .pcz-card{width:min(100%,430px);max-height:calc(100dvh - var(--consent-bottom) - var(--mobile-site-masthead-height,62px) - 8px);overflow-y:auto;overscroll-behavior:contain;}}',
    '@media(max-width:768px),(pointer:coarse){#pcz-banner .pcz-card{padding:10px;}#pcz-banner .pcz-copy{padding-right:52px;}#pcz-banner .pcz-btn,body.has-mobile-site-dock #pcz-banner .pcz-btn,#pcz-banner .pcz-inline-link{min-height:44px;}#pcz-banner .pcz-inline-link{display:inline-flex;align-items:center;}#pcz-banner .pcz-close{top:8px;right:8px;width:44px;height:44px;transform:none;}}',
    '@media(min-width:941px){body[data-page="home"].home-pattern-page #pcz-banner{padding-right:calc(300px + max(16px,env(safe-area-inset-right)));}body[data-page="home"].home-pattern-page #pcz-banner .pcz-card{width:min(760px,100%);}}'
  ].join('\n');

  const languages = {
    en: {
      bannerTitle: 'I value your privacy.',
      bannerDesc: 'Optional cookies help me improve this site. You choose what to allow.',
      acceptAll: 'Accept optional',
      rejectAll: 'Reject optional',
      managePrefs: 'Manage preferences',
      privacyPolicy: 'Privacy Policy',
      close: 'Close banner and use essential cookies only',
      modalTitle: 'Manage your privacy settings',
      modalLead: 'Choose optional services, then save. Necessary storage stays on.',
      shortLinkLocation: 'Short-link location settings on dshort.me',
      savePrefs: 'Save preferences',
      cancel: 'Cancel',
      closePrefs: 'Close',
      storageUnavailable: 'This browser could not save your choice. Optional services are off in this tab. Check your preferences when you return.',
      stateOn: 'On',
      stateOff: 'Off',
      stateAlwaysOn: 'Always on',
      categories: {
        necessary: {
          label: 'Strictly necessary',
          description: 'Saves your privacy choice. Core tool storage works independently of optional choices.'
        },
        analytics: {
          label: 'Analytics',
          description: 'Google Analytics measures visits, interactions and page performance to help improve the site.'
        },
        functional: {
          label: 'Functional',
          description: 'No extra service is enabled today. Core tool settings and drafts work when this is off.'
        },
        advertising: {
          label: 'Advertising',
          description: 'Allows Google ad storage, data use and personalization when Analytics is on. No separate ad service is loaded.'
        }
      },
      doNotSell: 'Do Not Sell/Share My Personal Information',
      gpcHonoured: 'Your browser sent a Global Privacy Control signal so we\'ve applied your opt‑out. You can adjust other preferences below.'
    },
    es: {
      bannerTitle: 'Valoro tu privacidad',
      bannerDesc: 'Utilizo cookies opcionales para entender el tráfico y mejorar el sitio. Elige el nivel con el que te sientas cómodo.',
      acceptAll: 'Aceptar opcionales',
      rejectAll: 'Rechazar opcionales',
      managePrefs: 'Administrar preferencias',
      privacyPolicy: 'Política de privacidad',
      close: 'Cerrar y usar solo cookies esenciales',
      modalTitle: 'Preferencias de privacidad',
      modalLead: 'Elige los servicios opcionales y guarda. El almacenamiento necesario sigue activo.',
      shortLinkLocation: 'Preferencias de ubicación de enlaces cortos en dshort.me',
      savePrefs: 'Guardar preferencias',
      cancel: 'Cancelar',
      closePrefs: 'Cerrar',
      storageUnavailable: 'El navegador no pudo guardar tu elección. Los servicios opcionales están desactivados en esta pestaña. Revisa tus preferencias cuando vuelvas.',
      stateOn: 'Sí',
      stateOff: 'No',
      stateAlwaysOn: 'Siempre activas',
      categories: {
        necessary: {
          label: 'Estrictamente necesarias',
          description: 'Guarda tu elección de privacidad. El almacenamiento básico de las herramientas es independiente de las opciones siguientes.'
        },
        analytics: {
          label: 'Analíticas',
          description: 'Google Analytics mide visitas, interacciones y el rendimiento de las páginas para ayudar a mejorar el sitio.'
        },
        functional: {
          label: 'Funcionales',
          description: 'Actualmente no activa ningún servicio adicional. Los ajustes y borradores de las herramientas funcionan aunque esté desactivada.'
        },
        advertising: {
          label: 'Publicidad',
          description: 'Permite el almacenamiento publicitario, uso de datos y personalización de Google si Analíticas está activada. No carga otro servicio publicitario.'
        }
      },
      doNotSell: 'No vender/compartir mi información personal',
      gpcHonoured: 'Su navegador envió una señal Global Privacy Control, así que hemos aplicado su exclusión. Puede ajustar otras preferencias a continuación.'
    }
  };
