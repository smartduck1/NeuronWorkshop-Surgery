"""Add a model-state boundary per mask to an isolated copy of the experimental Qwen engine."""
from pathlib import Path
import sys
from wsp_deck import sha
from wsp_verdict import require
HOOK=r'''
    // Search only. State follows a mask across its questions, never a change of weights.
    if (loop_run && pos_ == 0 && I.wsp.active && !I.batch && !I.seg) {
        std::ifstream in("switch.txt");
        std::string mask;
        if (!(in >> mask) || mask.size()!=36 || mask.find_first_not_of("01")!=std::string::npos) {
            err="invalid switch request"; return false;
        }
        static std::string last;
        static const auto pristine = *I.wsp.h_port;
        if (mask != last) {
            if (cudaStreamSynchronize(s) != cudaSuccess) { err="state fence failed"; return false; }
            auto& w=I.wsp;
            *w.h_port=pristine;
            using State=std::remove_reference_t<decltype(*w.d_state)>;
            State original{};
            for(int b=0;b<8;++b) original.pulse_phase[2*b]=1.0f;
            if (cudaMemcpyAsync(w.d_state, &original, sizeof(State), cudaMemcpyHostToDevice, s)!=cudaSuccess ||
                cudaMemsetAsync(w.d_v_in,0,128*sizeof(float),s)!=cudaSuccess ||
                cudaStreamSynchronize(s)!=cudaSuccess) { err="state restore failed"; return false; }
            w.last_step_s=w.turn_start_s=w.now_s();
            w.last_seen_file_seq=w.last_seen_calc_seq=w.last_published_ack=w.last_published_calc_ack=0;
            w.last_published_tok=0;
            w.flush_port_file();
            last=mask;
            std::fprintf(stderr,"[WSP-FENCE] %s\n",mask.c_str());
        }
    }
'''
def prepare(src,out):
    require(sha(src)=="b164fcab1ca6aa2088a2887b1792e773232f6c64cb864552137604e545c16cdc","unknown engine")
    data=src.read_bytes().decode()
    start="    if (I.wsp.active && !I.batch && !I.seg) I.wsp.sync_pre_step"
    require(data.count(start)==1,"unexpected prefill")
    with out.open("xb") as f:f.write(("#include <fstream>\n#include <type_traits>\n"+data.replace(start,HOOK+start)).encode())
    print(sha(out))
if __name__=="__main__":prepare(Path(sys.argv[1]),Path(sys.argv[2]))
