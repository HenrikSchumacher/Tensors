public:

/*!@brief Write to file.*/
bool WriteToFile( cref<std::filesystem::path> file ) const
{
    constexpr auto tag = ct_string("WriteToFile");
    
    std::ofstream stream;

    stream.open(file, std::ofstream::out );

    constexpr auto msg = ct_string(" Aborting.");
    
    if( !stream )
    {
        Msgr::eprint(tag, "Could not open file ", file, ".", msg);
        return false;
    }
    
    OutString s;
    WriteToOutString(s);
    stream << s;
    
    if( !stream )
    {
        Msgr::eprint(tag, "Failed to write to file.", msg);
        return false;
    }
    
    return true;
}


/*!@brief Export to `OutString`.*/
friend OutString & operator<<( OutString & s, const Class_T & c )
{
    (void)c.WriteToOutString(s);
    return s;
}

/*!@brief Export to `std::basic_ostream`.*/
template<typename C, typename T>
friend std::basic_ostream<C,T> & operator<<(std::basic_ostream<C,T> & stream, const Class_T & c)
{
    OutString s;
    s << c;
    return stream << s;
}

/*!@brief Write to OutString.*/
bool WriteToOutString( mref<OutString> s ) const
{
    [[maybe_unused]] constexpr auto tag = ct_string("WriteToOutString");
    
    TOOLS_PTIMER(timer,MethodName(tag));

    s.Put(RowCount());
    s.PutChar(' ');
    s.Put(ColCount());
    s.PutChar(' ');
    s.Put(NonzeroCount());
    s.PutChar('\n');
    s.PutVector<Format::Vector::Space>(outer.ReadAccess(), outer.Size() );
    s.PutChar('\n');
    s.PutVector<Format::Vector::Space>(inner.ReadAccess(), inner.Size() );
    s.PutChar('\n');
    s.PutVector<Format::Vector::Space>(values.ReadAccess(), values.Size() );
    s.PutChar('\n');
    
    return true;
}
