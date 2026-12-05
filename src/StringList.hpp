#pragma once

namespace Tensors
{
    /*!@brief A class to hold a list of strings within a single allocated `char` list. The positions of the substrings are stored in a separate list of integer positions.
     *
     * This should be more space efficent than a `std::vector<std::string>`.
     *
     * Queries with `operator[]` return a `std::string_view` into the `char` buffer.
     *
     * The `StringList` can be populated by a `Push` operator, which successively appends new substrings at the back of the list.
     *
     * @tparam Int_ The integer type used for indexing. It must be large enough to hold the number of characters in the whole `char` buffer. It is also used for storing references to the substrings. Hence, its size affects the byte count of this data structure.
     */
    template<IntQ Int_ = Size_T>
    class StringList final
    {
    public:
        
        using Char_T       = char;
        using Int          = Int_;
        using Class_T      = StringList;
        using RaggedList_T = RaggedList<Char_T,Int>;
        
    private:
        
        RaggedList<Char_T,Int> ragged_list;
        
    public:
        
        StringList()
        :   ragged_list{}
        {}
        
        
        StringList(
            const IntQ auto expected_sublist_count,
            const IntQ auto expected_element_count
        )
        :   ragged_list{ expected_sublist_count, expected_element_count}
        {}
        
        /*!@brief Return the number of substrings.*/
        Int StringCount() const
        {
            return ragged_list.SublistCount();
        }
        
        /*!@brief Return the total number of `char`s stored.*/
        Int CharCount() const
        {
            return ragged_list.ElementCount();
        }
        
        /*!@brief Return the total number of `char`s stored.*/
        Int CharacterCount() const
        {
            return ragged_list.ElementCount();
        }
        
        /*!@brief Return the maximal size of stored strings.*/
        Int MaxStringSize() const
        {
            return ragged_list.ElementCount();
        }

        /*!@brief Append a new substring to the back of the list.*/
        void Push( std::string_view s )
        {
            ragged_list.Push(s.begin(), int_cast<Int>(s.size()));
            ragged_list.FinishSublist();
        }
        
        /*!@brief Reallocated buffers to match the currently stored data. Beware, this invalidates pointers, references, and string views into this data structure.*/
        void ShrinkToFit()
        {
            ragged_list.ShrinkToFit();
        }
        
        /*!@brief Return a string view to the `i`-th substring. Beware that `Push` operations and `ShrinkToFit` may cause a reallocation of the internal `char` buffer; this may invalidate previously created string views.*/
        template<IntQ ExtInt>
        std::string_view operator[]( const ExtInt i ) const
        {
            auto sublist = ragged_list.Sublist(int_cast<Int>(i));
            return { sublist.begin(), sublist.end() };
        }
        
        
        const auto & Pointers() const
        {
            return ragged_list.Pointers();
        }
        
        const auto & Characters() const
        {
            return ragged_list.Elements();
        }
        
//        std::string_view StringView() const
//        {
//            return { &ragged_list.Elements().begin(), &ragged_list.Elements().end() };
//        }
        
        /*!@brief Return the number of allocated bytes in this data structure.*/
        Size_T AllocatedByteCount() const
        {
            return ragged_list.AllocatedByteCount();
        }
        
        
    public:

        /*!@brief Export to file.*/
        bool WriteToFile( cref<std::filesystem::path> file ) const
        {
            std::ofstream stream;

            stream.open(file, std::ofstream::out );
            
            constexpr auto msg = ct_string(". Aborting.");

            if( !stream )
            {
                Msgr::eprint("WriteToFile", "Could not open file ", file, msg);
                return false;
            }

            OutString s;
            WriteToOutString(s);
            stream << s;
            
            if( !stream )
            {
                Msgr::eprint("WriteToFile", "Failed to write to file ", file, msg);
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
        friend std::basic_ostream<C,T> & operator<<(
            std::basic_ostream<C,T> & stream, const Class_T & c
        )
        {
            OutString s;
            s << c;
            return stream << s;
        }


        /*!@brief Export to `OutString`.*/
        bool WriteToOutString( mref<OutString> s ) const
        {
            s << ClassName();

            s.PutChars("\nbegin");
            s.PutChars("\nstring_count ").Put(StringCount());
            s.PutChars("\nchar_count ").Put(CharCount());
            
            s.PutChars("\npointers\n");
            s.PutArray(ragged_list.ptrs.container_0.ReadAccess(), true, ragged_list.ptrs.Size(), "", " ", "");
            
            s.PutChars("\nstring\n");
            s.PutChars(ragged_list.elements.container_0.data(), ToSize_T(ragged_list.elements.Size()) );
            
            s.PutChars("\nend\n");
            
            return true;
        }

        
    public:

        /*!@brief Import from file.
         *
         * CAUTION: This uses a parser that takes everything very literal. For example, reading will fail if any separator does not exactly match the expectations. Additional whitespace will _not_ be ignored and lead to failure. Better use this only on files generated by `WriteToFile` and only for the same class template with exactly the same template parameters.
         */
        static Class_T FromFile( cref<std::filesystem::path> file )
        {
            Tools::InString s (file);

            return FromInString(s);
        }

        /*!@brief Import from `InString`.*/
        friend InString & operator>>( InString & s, Class_T & c )
        {
            c = Class_T::FromInString(s);
            return s;
        }


        /*!@brief Import from `InString`.
         *
         * CAUTION: This is a very literal parser. For example, reading will fail if any separator does not exactly match the expectations. Additional whitespace will _not_ be accepted and lead to failure. Better use this only on strings originally generated by `WriteToOutString` and only for the same class template with exactly the same template parameters.
         */
        static StringList FromInString( mref<Tools::InString> s )
        {
            constexpr auto msg = ct_string(". Returning empty FromInString.");
            
            // needs to know all member variables

            if( s.FailedQ() )
            {
                Msgr::eprint("FromInString", "InString is in failure state", msg);
                return StringList();
            }
            
            const auto name = ClassName();
            
            s.SkipChars(&name[0],name.size());
            if( s.FailedQ() )
            {
                Msgr::eprint("FromInString", "InString does not start with \"", name, "\". Maybe there is a type mismatch", msg);
                return StringList();
            }
            
            s.SkipChars("\nbegin");
            
            Int string_count = 0;
            Int char_count = 0;
            
            s.SkipChars("\nstring_count ");
            s.Take(string_count);
            s.SkipChars("\nchar_count ");
            s.Take(char_count);
            
            StringList list (string_count, char_count);
            
            list.ragged_list.ptrs.current_size = string_count + Int{1};
            list.ragged_list.elements.current_size = char_count;
            
            s.SkipChars("\npointers\n");
            s.TakeArray(list.ragged_list.ptrs.container_0.WriteAccess(),
                string_count + Int{1}, "", " ", ""
            );
            
            s.SkipChars("\nstring\n");
            s.TakeChars(list.ragged_list.elements.container_0.data(), ToSize_T(char_count));
            
            s.SkipChars("\nend\n");
            
            if( s.FailedQ() )
            {
                Msgr::eprint("FromInString", "Failed to read from InString", msg);
                return StringList();
            }
            
            return list;
        }
        
    public:
        
        using Msgr = Tools::Messenger<Class_T>;

        template<typename A>
        static consteval auto MethodName( const A & tag )
        {
            return Msgr::MethodName(tag);
        }
        
        static consteval auto ClassName()
        {
            return ct_string("StringList<") + TypeName<Int> + ">";
        }
        
    }; // class StringList
}
