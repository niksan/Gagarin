Unicode true
!include "MUI2.nsh"
!include "x64.nsh"
!include "FileFunc.nsh"
!define KEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\StrataNiksan"
!define ROOT "$LOCALAPPDATA\Programs\Strata-Niksan"
Name "Strata Desktop 0.2.46 (niksan)"
OutFile "${OUTPUT}"
RequestExecutionLevel user
SetCompressor /SOLID zlib
SetOverwrite on
VIProductVersion "0.2.46.2"
VIAddVersionKey "ProductName" "Strata Desktop (niksan)"
VIAddVersionKey "FileDescription" "Strata Desktop • Muse Glimmer for Windows x64"
VIAddVersionKey "FileVersion" "0.2.46.2"
VIAddVersionKey "LegalCopyright" "Strata contributors, MIT"
!define MUI_ICON "..\..\app\desktop\src-tauri\icons\icon.ico"
!define MUI_WELCOMEFINISHPAGE_BITMAP "..\..\app\desktop\src-tauri\nsis\sidebar.bmp"
!define MUI_WELCOMEPAGE_TEXT "Перед обновлением закройте Strata, в том числе в области уведомлений.$\r$\n$\r$\nПрофиль и модели сохранятся. Для Muse на RTX 3090 выберите GSQ-RCO IQ3_S, DFlash-2, одно задание и отключите обработку изображений.$\r$\n$\r$\nДля запуска нужны WebView2 и подходящий драйвер. Основной движок и модели загружаются отдельно."
!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_LICENSE "${STAGE}\LICENSE.txt"
!insertmacro MUI_PAGE_INSTFILES
!define MUI_FINISHPAGE_RUN "$INSTDIR\strata-desktop.exe"
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "Russian"
Var extract
Var slot
Function .onInit
  ${IfNot} ${RunningX64}
    MessageBox MB_OK "Требуется Windows x64." /SD IDOK
    Abort
  ${EndIf}
  ${GetParameters} $0
  ClearErrors
  ${GetOptions} $0 "/EXTRACTONLY" $1
  IfErrors normal
  StrCpy $extract "1"
  StrCpy $INSTDIR "$EXEDIR\Strata-Extracted"
  IfFileExists "$INSTDIR\*.*" 0 done
  Abort
  normal:
  StrCpy $INSTDIR "${ROOT}"
  done:
FunctionEnd

!macro Tree folder
  SetOutPath "$slot\${folder}"
  File /r /x __pycache__ "${STAGE}\${folder}\*.*"
!macroend

Section
  StrCpy $slot "$INSTDIR"
  StrCmp $extract "1" unpack
  ; Use a sibling directory so the current build stays runnable until the final swap.
  StrCpy $slot "$INSTDIR.installing"
  IfFileExists "$slot\*.*" conflict
  IfFileExists "$INSTDIR.previous\*.*" conflict
  IfFileExists "$INSTDIR\*.*" 0 unpack
  IfFileExists "$INSTDIR\strata-desktop.exe" 0 conflict
  IfFileExists "$INSTDIR\Uninstall.exe" 0 conflict
  checkOpen:
  System::Call 'kernel32::CreateFileW(w "$INSTDIR\strata-desktop.exe", i 0x40000000, i 0, p 0, i 3, i 128, p 0) p.r0'
  StrCmp $0 -1 retryClose
  System::Call 'kernel32::CloseHandle(p r0)'
  Goto unpack
  retryClose:
  MessageBox MB_RETRYCANCEL|MB_ICONEXCLAMATION "Закройте Strata, в том числе в области уведомлений, и нажмите «Повторить»." /SD IDCANCEL IDRETRY checkOpen
  Abort
  conflict:
  MessageBox MB_OK|MB_ICONSTOP "Обнаружена незавершённая установка или посторонние файлы в папке Strata-Niksan. Файлы сохранены." /SD IDOK
  Abort
  unpack:
  SetOutPath "$slot"
  File "${STAGE}\strata-desktop.exe"
  File "${STAGE}\LICENSE.txt"
  File "${STAGE}\LICENSE-ggml.txt"
  !insertmacro Tree host
  !insertmacro Tree control
  !insertmacro Tree node
  !insertmacro Tree harness
  !insertmacro Tree cards
  !insertmacro Tree engine-bundle
  StrCmp $extract "1" finish
  WriteUninstaller "$slot\Uninstall.exe"
  SetOutPath "$LOCALAPPDATA\Programs"
  ClearErrors
  IfFileExists "$INSTDIR\*.*" 0 swap
  Rename "$INSTDIR" "$INSTDIR.previous"
  IfErrors failed
  swap:
  Rename "$slot" "$INSTDIR"
  IfErrors 0 success
  IfFileExists "$INSTDIR.previous\*.*" 0 failed
  Rename "$INSTDIR.previous" "$INSTDIR"
  failed:
  MessageBox MB_OK|MB_ICONSTOP "Не удалось обновить приложение. Проверьте папку $INSTDIR." /SD IDOK
  Abort
  success:
  SetOutPath "$INSTDIR"
  CreateShortcut "$SMPROGRAMS\Strata (niksan).lnk" "$INSTDIR\strata-desktop.exe"
  CreateShortcut "$DESKTOP\Strata (niksan).lnk" "$INSTDIR\strata-desktop.exe"
  WriteRegStr HKCU "${KEY}" "DisplayName" "Strata Desktop (niksan)"
  WriteRegStr HKCU "${KEY}" "DisplayVersion" "0.2.46.2"
  WriteRegStr HKCU "${KEY}" "DisplayIcon" "$INSTDIR\strata-desktop.exe"
  WriteRegStr HKCU "${KEY}" "UninstallString" '"$INSTDIR\Uninstall.exe"'
  IfFileExists "$INSTDIR.previous\strata-desktop.exe" 0 finish
  RMDir /r "$INSTDIR.previous\control"
  RMDir /r "$INSTDIR.previous\node"
  RMDir /r "$INSTDIR.previous\harness"
  RMDir /r "$INSTDIR.previous\host"
  RMDir /r "$INSTDIR.previous\cards"
  RMDir /r "$INSTDIR.previous\engine-bundle"
  Delete "$INSTDIR.previous\strata-desktop.exe"
  Delete "$INSTDIR.previous\LICENSE.txt"
  Delete "$INSTDIR.previous\LICENSE-ggml.txt"
  Delete "$INSTDIR.previous\Uninstall.exe"
  RMDir "$INSTDIR.previous"
  finish:
SectionEnd
Section "Uninstall"
  StrCmp $INSTDIR "${ROOT}" +2
  Abort
  Delete "$SMPROGRAMS\Strata (niksan).lnk"
  Delete "$DESKTOP\Strata (niksan).lnk"
  Delete "$INSTDIR\strata-desktop.exe"
  Delete "$INSTDIR\LICENSE.txt"
  Delete "$INSTDIR\LICENSE-ggml.txt"
  RMDir /r "$INSTDIR\host"
  RMDir /r "$INSTDIR\control"
  RMDir /r "$INSTDIR\node"
  RMDir /r "$INSTDIR\harness"
  RMDir /r "$INSTDIR\cards"
  RMDir /r "$INSTDIR\engine-bundle"
  Delete "$INSTDIR\Uninstall.exe"
  RMDir "$INSTDIR"
  DeleteRegKey HKCU "${KEY}"
SectionEnd
