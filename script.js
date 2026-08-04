const API = "http://127.0.0.1:8000";

function token(){ return localStorage.getItem("av_token"); }
function user(){ return JSON.parse(localStorage.getItem("av_user") || "null"); }

async function api(path, options = {}){
  const headers = {"Content-Type":"application/json", ...(options.headers || {})};

  if(token()){
    headers.Authorization = `Bearer ${token()}`;
  }

  const response = await fetch(API + path, {...options, headers});

  let data = {};
  try{
    data = await response.json();
  }catch{
    data = {};
  }

  if(!response.ok){
    let errorMessage = "Request failed";

    if(typeof data.detail === "string"){
      errorMessage = data.detail;
    }else if(Array.isArray(data.detail)){
      errorMessage = data.detail.map(error => {
        const field = error.loc
          .filter(item => item !== "body")
          .join(" → ");

        return `${field}: ${error.msg}`;
      }).join("\n");
    }else if(data.detail && typeof data.detail === "object"){
      errorMessage = JSON.stringify(data.detail);
    }

    throw new Error(errorMessage);
  }

  return data;
}

function money(value){
  return new Intl.NumberFormat("en-IN",{style:"currency",currency:"INR",maximumFractionDigits:0}).format(value || 0);
}

function message(el, text, error=false){
  el.textContent = text;
  el.className = error ? "notice error" : "notice";
  el.classList.remove("hidden");
}

function logout(){
  localStorage.removeItem("av_token");
  localStorage.removeItem("av_user");
  location.href = "login.html";
}

function requireLogin(role=null){
  const current = user();
  if(!token() || !current){ location.href="login.html"; return null; }
  if(role && current.role !== role){ location.href="dashboard.html"; return null; }
  return current;
}

async function populateOptions(form){
  const options = await api("/options");
  for(const key of ["name","fuel","seller_type","transmission","owner"]){
    const select = form.querySelector(`[name="${key}"]`);
    if(!select) continue;
    select.innerHTML = `<option value="">Select</option>` +
      options[key].map(v=>`<option value="${v}">${v}</option>`).join("");
  }
}

function vehiclePayload(form){
  const f = new FormData(form);
  return {
    name:f.get("name"),
    year:Number(f.get("year")),
    km_driven:Number(f.get("km_driven")),
    fuel:f.get("fuel"),
    seller_type:f.get("seller_type"),
    transmission:f.get("transmission"),
    owner:f.get("owner"),
    mileage:Number(f.get("mileage")),
    engine:Number(f.get("engine")),
    max_power:Number(f.get("max_power")),
    torque:Number(f.get("torque")),
    seats:Number(f.get("seats"))
  };
}


function currentPageRole(){
  const current = user();
  return current ? current.role : null;
}

function safeText(value){
  return String(value ?? "")
    .replaceAll("&","&amp;")
    .replaceAll("<","&lt;")
    .replaceAll(">","&gt;")
    .replaceAll('"',"&quot;");
}
