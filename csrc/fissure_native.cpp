#include "blocks.hpp"
#include "graph.hpp"
#include "propose.hpp"
#include "pair.hpp"

using namespace fissure;

namespace {
template <class F>
int guard(F&& f) {
  try {
    f();
    return 0;
  } catch (const std::bad_alloc&) {
    return 1;
  } catch (const std::domain_error&) {
    return 3;
  } catch (const std::range_error&) {
    return 4;
  } catch (...) {
    return 2;
  }
}
}  // namespace

extern "C" int fissure_lanes() { return kLanes; }

#include "api_dense.inc"
#include "api_rows.inc"
#include "api_blocks.inc"
#include "api_neighbors.inc"
#include "api_graph.inc"
#include "api_propose.inc"
#include "api_coarsen.inc"
