// Compiled with AVX2, and used only where the processor has it.
#include <type_traits>
#define TURBOSCI_LOOPS kAvx2
#define TURBOSCI_NAME "avx2"
#include "image_loops.inl"
