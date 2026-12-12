public:

/*!@brief Import from file.*/
static Class_T FromFile( cref<std::filesystem::path> file, const Int thread_count_ )
{
    TOOLS_PTIMER(timer,MethodName("FromFile"));
    
    Tools::InString s (file);
    return FromInString(s,thread_count_);
}

/*!@brief Import from FromInString.*/
static MatrixCSR FromInString( mref<Tools::InString> s, const Int thread_count_ )
{
    constexpr auto tag = ct_string("FromInString");
    
    TOOLS_PTIMER(timer,MethodName(tag));
    
    if( s.FailedQ() )
    {
        Msgr::eprint(tag, "InString is in failed state. Aborting.");
        return MatrixCSR();
    }
    
    Int m_;
    Int n_;
    LInt nnz_;
    
    s.SkipWhiteSpace();
    s.Take(m_);
    s.SkipWhiteSpace();
    s.Take(n_);
    s.SkipWhiteSpace();
    s.Take(nnz_);
    s.SkipWhiteSpace();
    
    MatrixCSR A ( m_, n_, nnz_, thread_count_ );
    
    s.TakeVector<Format::Vector::Space>(A.outer.WriteAccess(), A.outer.Size() );
    s.SkipWhiteSpace();
    s.TakeVector<Format::Vector::Space>(A.inner.WriteAccess(), A.inner.Size() );
    s.SkipWhiteSpace();
    s.TakeVector<Format::Vector::Space>(A.values.WriteAccess(), A.values.Size() );
    
    if( s.FailedQ() )
    {
        Msgr::eprint(tag, "Error occurred when reading from InString. Returning empty object.");
        return MatrixCSR();
    }
    
    return A;
}
