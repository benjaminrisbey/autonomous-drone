export const ACCENT="var(--lime)",SECOND="var(--cyan)",THIRD="var(--lilac)",INK="var(--white)",QUIET="var(--dim)",PANEL="var(--plate)",YEL="var(--orange)",GRN="var(--green)";
const L={g:"green",y:"lime",r:"red",b:"cyan",n:"grey",w:"orange"};
export const flag=(l,s,m="")=>`<span class="flag ${L[l]||l}"${m}>${s}</span>`,dot=l=>`<i class="chip ${L[l]}"></i>`,part=()=>"",seg=()=>"",asking=()=>"";
