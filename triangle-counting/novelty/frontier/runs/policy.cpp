#include "owner.cpp"

enum class Route { quotient, view, degree };

Route decide(const Estimate& x, bool allow_contract=true, bool fraction_only=false) {
    if(allow_contract && x.duplicate >= 0.125 && (fraction_only || x.duplicate*x.deg_work >= 6.0))
        return Route::quotient;
    return x.id_work <= 4*x.deg_work ? Route::view : Route::degree;
}

U64 policy_count(const Input& g, bool allow_contract=true, bool fraction_only=false) {
    Route route=g.offset.size()<=1025 ? Route::degree : decide(estimate(g),allow_contract,fraction_only);
    if(route==Route::quotient) {
        auto c=scan_repair(g);
        return compact_owner<false>(g,c);
    }
    if(route==Route::view)return view_count(g);
    return direct_count<false>(direct_forward(g));
}
