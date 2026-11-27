import {useEffect, useRef, useState} from 'react';
import { Camera, Download, Sparkles, Clock3, AlertTriangle } from 'lucide-react';
import ImageDropzone from './components/ImageDropzone';
import LatentControls from './components/LatentControls';
import {health, predict, loadDemo} from './services/api';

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
  const [latentEnabled, setLatentEnabled] = useState(false);
  const [latentAlpha, setLatentAlpha] = useState(0.5);
  const videoRef = useRef(null); const cameraStream = useRef(null); const fileRef = useRef(null);
  useEffect(() => {health().then(setStatus).catch(()=>setStatus({model_ready:false}));}, []);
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
      const {image, clientMs, serverMs} = await predict(file, latentEnabled&&status?.latent_available ? latentAlpha : null);
      setClientLatency(clientMs);
      if(outputUrl) URL.revokeObjectURL(outputUrl);
      setOutputUrl(URL.createObjectURL(image));
      setLatency(serverMs);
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
      {status?.latent_available&&<LatentControls enabled={latentEnabled} alpha={latentAlpha} busy={busy} onEnabled={setLatentEnabled} onAlpha={setLatentAlpha}/>}
      <ImageDropzone inputRef={fileRef} onFile={selectFile}/>
      <div className="actions"><button className="outline" onClick={startCamera}><Camera size={17}/>{cameraOn?'Arrêter':'Webcam'}</button><button disabled={!file||busy} onClick={colorize}><Sparkles size={17}/>{busy?'Colorisation en cours…':'Coloriser'}</button></div>
      <video ref={videoRef} autoPlay muted playsInline style={{display:cameraOn?'block':'none',width:'100%',marginTop:14,borderRadius:12}}/>
      {cameraOn&&<button className="outline" onClick={capture}>Capturer la photo</button>}
      <p className="muted">Exemples de démonstration :</p><div className="samples">{[1,2,3].map(i=><button type="button" className="sampleButton" key={i} aria-label={`Charger l'exemple ${i}`} onClick={async()=>{try{selectFile(await loadDemo(i));}catch(error){setError(error.message);}}}><img src={`/examples/sample${i}.png`} alt={`Exemple ${i}`}/></button>)}</div>
    </article><article className="panel"><h2>Résultat</h2>{!outputUrl?<div className="empty"><Sparkles size={36}/><strong>La colorisation apparaîtra ici.</strong><span>Comparez ensuite l'avant et l'après en déplaçant le curseur.</span></div>:<><div className="comparison" style={{'--pos':position+'%'}}><img src={outputUrl} className="after" alt="Image colorisée"/><div className="before"><img src={inputUrl} alt="Image originale"/></div><input type="range" min="0" max="100" value={position} onChange={e=>setPosition(Number(e.target.value))} aria-label="Comparaison avant après"/><div className="handle"/></div><div className="resultActions"><span><Clock3 size={16}/> {latency===null?'Latence serveur indisponible':`${latency.toFixed(1)} ms (serveur)`} / {clientLatency?.toFixed(1)} ms (client)</span><a href={outputUrl} download="colorized.png"><Download size={17}/> Télécharger PNG</a></div></>}
    {error&&<div role="alert" className="error"><AlertTriangle size={17}/>{error}</div>}</article></section>
    <footer>COCO 2017 · PyTorch · MLflow · DVC · FastAPI · React · ONNX Runtime · Projet académique</footer>
  </main>;
}
