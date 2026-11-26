import React, {useEffect, useRef, useState} from 'react';
import { UploadCloud, Camera, Download, Sparkles, Clock3, AlertTriangle, RefreshCw } from 'lucide-react';

const API = import.meta.env.VITE_API_URL || 'http://localhost:8000';

export default function App() {
  const [file, setFile] = useState(null);
  const [inputUrl, setInputUrl] = useState(null);
  const [outputUrl, setOutputUrl] = useState(null);
  const [position, setPosition] = useState(50);
  const [latency, setLatency] = useState(null);
  const [clientLatency, setClientLatency] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [status, setStatus] = useState(null);
  const [cameraOn, setCameraOn] = useState(false);
  const videoRef = useRef(null); const cameraStream = useRef(null); const fileRef = useRef(null);
  useEffect(() => {fetch(`${API}/health`).then(x=>x.json()).then(setStatus).catch(()=>setStatus({model_ready:false}));}, []);
  useEffect(()=>()=>{cameraStream.current?.getTracks().forEach(t=>t.stop())}, []);
  function selectFile(f) {
    if (!f) return;
    if (!f.type.startsWith('image/')) {setError('Choisis une image JPEG ou PNG.');return;}
    if(f.size>10*1024*1024) {setError('Fichier supérieur à 10 Mo.');return;}
    if(inputUrl) URL.revokeObjectURL(inputUrl);
    if(outputUrl) URL.revokeObjectURL(outputUrl);
    setFile(f); setInputUrl(URL.createObjectURL(f));setOutputUrl(null);setLatency(null);setClientLatency(null);setError('');
  }
  async function colorize() {
    if(!file) return;
    setBusy(true);setError('');
    try{
      const form=new FormData();form.append('file',file);
      const started=performance.now();
      const response=await fetch(`${API}/predict/visualize`,{method:'POST',body:form});
      if(!response.ok){let err;try{err=await response.json()}catch{};throw new Error(err?.detail||`HTTP ${response.status}`)}
      const image=await response.blob();
      setClientLatency(performance.now()-started);
      if(outputUrl) URL.revokeObjectURL(outputUrl);
      setOutputUrl(URL.createObjectURL(image));
      const serverHeader=response.headers.get('X-Inference-Latency-Ms');
      const serverMs=serverHeader===null?null:Number(serverHeader);
      setLatency(serverMs!==null&&Number.isFinite(serverMs)&&serverMs>=0?serverMs:null);
    }catch(e){setError(`Échec de l'inférence : ${e.message}`)}finally{setBusy(false)}
  }
  async function startCamera() {
    try {
      if(cameraOn){cameraStream.current?.getTracks().forEach(t=>t.stop());setCameraOn(false);return}
      const stream=await navigator.mediaDevices.getUserMedia({video:true});cameraStream.current=stream;
      if(videoRef.current)videoRef.current.srcObject=stream;
      setCameraOn(true);setError('');
    }catch(e){setError(`Caméra indisponible : ${e.message}`)}
  }
  function capture(){const v=videoRef.current;if(!v||!v.videoWidth)return;
    const c=document.createElement('canvas');c.width=v.videoWidth;c.height=v.videoHeight;
    c.getContext('2d').drawImage(v,0,0);c.toBlob(b=>selectFile(new File([b],'webcam.png',{type:'image/png'})),'image/png');
    cameraStream.current?.getTracks().forEach(t=>t.stop());setCameraOn(false);
  }
  return <main>
    <header><div className="brand"><Sparkles size={22}/> Chromatica <small>AI LAB</small></div><span className="status"><i className={status?.model_ready?'green':'red'}/> {status?.model_ready?'Modèle prêt':'Modèle indisponible'}</span></header>
    <section className="hero"><p className="eyebrow">PROJET DEEP LEARNING AVANCÉ · COCO 2017</p><h1>Rendez la couleur<br/><em>à vos souvenirs.</em></h1><p>Colorisation d'images noir et blanc par intelligence artificielle générative. Pipeline U-Net / Pix2Pix, modèle ONNX et API FastAPI.</p></section>
    <section className="columns"><article className="panel"><h2>Votre image</h2><p className="muted">Chargez une image ou prenez une photo avec votre webcam.</p>
      <div className="drop" onDragOver={e=>e.preventDefault()} onDrop={e=>{e.preventDefault();selectFile(e.dataTransfer.files[0])}} onClick={()=>fileRef.current?.click()}>
      <UploadCloud size={32}/><strong>Déposer ou sélectionner</strong><span>JPEG · PNG · WEBP · jusqu'à 10 Mo</span><input ref={fileRef} type="file" accept="image/png,image/jpeg,image/webp" hidden onChange={e=>selectFile(e.target.files[0])}/></div>
      <div className="actions"><button className="outline" onClick={startCamera}><Camera size={17}/>{cameraOn?'Arrêter':'Webcam'}</button><button disabled={!file||busy} onClick={colorize}><Sparkles size={17}/>{busy?'Colorisation en cours…':'Coloriser'}</button></div>
      <video ref={videoRef} autoPlay muted playsInline style={{display:cameraOn?'block':'none',width:'100%',marginTop:14,borderRadius:12}}/>
      {cameraOn&&<button className="outline" onClick={capture}>Capturer la photo</button>}
      <p className="muted">Exemples de démonstration :</p><div className="samples">{[1,2,3].map(i=><img key={i} src={`/examples/sample${i}.png`} alt={`Exemple ${i}`} onClick={async()=>{const res=await fetch(`/examples/sample${i}.png`);selectFile(new File([await res.blob()],`sample${i}.png`,{type:'image/png'}))}}/>)}</div>
    </article><article className="panel"><h2>Résultat</h2>{!outputUrl?<div className="empty"><Sparkles size={36}/><strong>La colorisation apparaîtra ici.</strong><span>Comparez ensuite l'avant et l'après en déplaçant le curseur.</span></div>:<><div className="comparison" style={{'--pos':position+'%'}}><img src={outputUrl} className="after" alt="Image colorisée"/><div className="before"><img src={inputUrl} alt="Image originale"/></div><input type="range" min="0" max="100" value={position} onChange={e=>setPosition(Number(e.target.value))} aria-label="Comparaison avant après"/><div className="handle"/></div><div className="resultActions"><span><Clock3 size={16}/> {latency===null?'Latence serveur indisponible':`${latency.toFixed(1)} ms (serveur)`} / {clientLatency?.toFixed(1)} ms (client)</span><a href={outputUrl} download="colorized.png"><Download size={17}/> Télécharger PNG</a></div></>}
    {error&&<div role="alert" className="error"><AlertTriangle size={17}/>{error}</div>}</article></section>
    <footer>COCO 2017 · PyTorch · MLflow · DVC · FastAPI · React · ONNX Runtime · Projet académique</footer>
  </main>;
}
