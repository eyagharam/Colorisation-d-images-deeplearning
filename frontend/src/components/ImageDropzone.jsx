import {UploadCloud} from 'lucide-react';

export default function ImageDropzone({inputRef, onFile}) {
  return <div className="drop" role="button" tabIndex={0}
    onKeyDown={event => {if (event.key === 'Enter' || event.key === ' ') {event.preventDefault(); inputRef.current?.click();}}}
    onDragOver={event => event.preventDefault()}
    onDrop={event => {event.preventDefault(); onFile(event.dataTransfer.files[0]);}}
    onClick={() => inputRef.current?.click()}>
    <UploadCloud size={32}/><strong>Déposer ou sélectionner</strong>
    <span>JPEG · PNG · WEBP · jusqu'à 10 Mo</span>
    <input ref={inputRef} type="file" accept="image/png,image/jpeg,image/webp" hidden
      onChange={event => onFile(event.target.files[0])}/>
  </div>;
}
