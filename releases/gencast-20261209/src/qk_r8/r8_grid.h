inline unsigned R8GridX(unsigned cols) {
  switch (cols) {
    case 4096: return 128;
    case 7168: return 224;
    case 7680: return 960;
    case 8192: return 256;
    default: return 0;
  }
}
