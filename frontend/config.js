// frontend/config.js
window.ICV = {
  API_BASE: "http://127.0.0.1:8000",
  get actor() {
    return localStorage.getItem("icv_actor") || "adjuster_demo";
  },
  setActor(v) {
    localStorage.setItem("icv_actor", v);
  },
};